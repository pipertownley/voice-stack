use std::sync::Arc;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info};
use uuid::Uuid;

use crate::session::SessionEvent;
use crate::upstream::{SegmentResult, UpstreamSender};

const AGENT_CAPACITY: usize = 32;

#[derive(Debug)]
pub struct AgentJob {
    pub session_id: Uuid,
    pub turn_id: Uuid,
    pub generation: u64,
    pub result: SegmentResult,
    pub reply: mpsc::Sender<SessionEvent>,
    pub cancel: CancellationToken,
}

#[derive(Debug)]
pub enum AgentCommand {
    Job(AgentJob),
}

#[derive(Clone)]
pub struct AgentActorHandle(mpsc::Sender<AgentCommand>);

impl AgentActorHandle {
    pub async fn send(&self, job: AgentJob) {
        let _ = self.0.send(AgentCommand::Job(job)).await;
    }
}

pub struct AgentActor;

impl AgentActor {
    pub fn start(upstream: Arc<dyn UpstreamSender>) -> AgentActorHandle {
        let (tx, mut rx) = mpsc::channel(AGENT_CAPACITY);

        tokio::spawn(async move {
            while let Some(AgentCommand::Job(job)) = rx.recv().await {
                let upstream = upstream.clone();
                tokio::spawn(async move {
                    let seg_start = job.result.seg_start;
                    let session_id = job.session_id;
                    let turn_id = job.turn_id;
                    let upstream_start = std::time::Instant::now();
                    let generation = job.generation;

                    tokio::select! {
                        () = job.cancel.cancelled() => {
                            debug!(%session_id, %turn_id, "agent job cancelled");
                        }
                        res = upstream.send(job.result) => {
                            if job.cancel.is_cancelled() {
                                debug!(%session_id, %turn_id, "agent response dropped after cancellation");
                                return;
                            }
                            match res {
                                Ok(Some(response)) => {
                                    let latency_ms = upstream_start.elapsed().as_millis();
                                    let total_ms = seg_start.elapsed().as_millis();
                                    debug!(%session_id, %turn_id, latency_ms, total_ms, "agent responded");
                                    let _ = job.reply.send(SessionEvent::AgentResponse {
                                        session_id,
                                        generation,
                                        response,
                                        latency_ms,
                                        total_ms,
                                    }).await;
                                }
                                Ok(None) => {
                                    debug!(%session_id, %turn_id, "agent returned no response");
                                }
                                Err(e) => {
                                    error!(%session_id, %turn_id, error = %e, "upstream send failed");
                                    let _ = job.reply.send(SessionEvent::Error {
                                        session_id,
                                        source: "agent",
                                        message: e.to_string(),
                                    }).await;
                                }
                            }
                        }
                    }
                });
            }
            info!("agent actor stopped");
        });

        AgentActorHandle(tx)
    }
}
