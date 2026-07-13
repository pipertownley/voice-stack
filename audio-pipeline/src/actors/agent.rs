use std::sync::Arc;

use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info};
use uuid::Uuid;

use crate::session::SessionEvent;
use crate::upstream::{AgentStreamEvent, SegmentResult, UpstreamSender};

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

                    let mut stream = tokio::select! {
                        () = job.cancel.cancelled() => {
                            debug!(%session_id, %turn_id, "agent job cancelled");
                            return;
                        }
                        res = upstream.send_stream(job.result) => match res {
                            Ok(stream) => stream,
                            Err(e) => {
                                error!(%session_id, %turn_id, error = %e, "upstream send failed");
                                let _ = job.reply.send(SessionEvent::Error {
                                    session_id,
                                    source: "agent",
                                    message: e.to_string(),
                                }).await;
                                return;
                            }
                        }
                    };

                    let mut got_final = false;
                    let mut first_delta_ms: Option<u128> = None;
                    loop {
                        let event = tokio::select! {
                            () = job.cancel.cancelled() => {
                                debug!(%session_id, %turn_id, "agent stream cancelled");
                                return;
                            }
                            event = stream.next() => event,
                        };
                        match event {
                            Some(Ok(AgentStreamEvent::Delta { text })) => {
                                if first_delta_ms.is_none() {
                                    let elapsed = upstream_start.elapsed().as_millis();
                                    first_delta_ms = Some(elapsed);
                                    info!(%session_id, %turn_id, first_delta_ms = elapsed, "first agent delta");
                                }
                                let _ = job.reply.send(SessionEvent::AgentDelta {
                                    session_id,
                                    generation,
                                    text,
                                }).await;
                            }
                            Some(Ok(AgentStreamEvent::ToolCall { name, .. })) => {
                                debug!(%session_id, %turn_id, tool = %name, "agent tool call");
                            }
                            Some(Ok(AgentStreamEvent::Final { text, thinking, tool_calls })) => {
                                let latency_ms = upstream_start.elapsed().as_millis();
                                let total_ms = seg_start.elapsed().as_millis();
                                debug!(%session_id, %turn_id, latency_ms, total_ms, "agent responded");
                                let _ = job.reply.send(SessionEvent::AgentResponse {
                                    session_id,
                                    generation,
                                    response: crate::upstream::AgentResponse { text, thinking, tool_calls },
                                    latency_ms,
                                    total_ms,
                                }).await;
                                got_final = true;
                            }
                            Some(Ok(AgentStreamEvent::Error { message })) => {
                                error!(%session_id, %turn_id, %message, "agent stream error event");
                                let _ = job.reply.send(SessionEvent::Error {
                                    session_id,
                                    source: "agent",
                                    message,
                                }).await;
                            }
                            Some(Err(e)) => {
                                error!(%session_id, %turn_id, error = %e, "agent stream failed");
                                let _ = job.reply.send(SessionEvent::Error {
                                    session_id,
                                    source: "agent",
                                    message: e.to_string(),
                                }).await;
                                return;
                            }
                            None => break,
                        }
                    }
                    if !got_final {
                        debug!(%session_id, %turn_id, "agent returned no response");
                    }
                });
            }
            info!("agent actor stopped");
        });

        AgentActorHandle(tx)
    }
}
