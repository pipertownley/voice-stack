use std::sync::Arc;

use tokio::sync::mpsc;
use tracing::{debug, error, info};
use uuid::Uuid;

use crate::ai_memory::SpeakerRole;
use crate::session::SessionEvent;
use crate::speaker::SpeakerMatcher;
use crate::speaker_id::SpeakerIdClient;

const SPEAKER_ID_CAPACITY: usize = 32;

#[derive(Debug)]
pub struct SpeakerIdJob {
    pub session_id: Uuid,
    pub turn_id: Uuid,
    pub segment_generation: u64,
    pub audio: Arc<[i16]>,
    pub duration_ms: u64,
    pub reply: mpsc::Sender<SessionEvent>,
}

#[derive(Debug)]
pub enum SpeakerIdCommand {
    Job(SpeakerIdJob),
}

#[derive(Clone)]
pub struct SpeakerIdActorHandle(mpsc::Sender<SpeakerIdCommand>);

impl SpeakerIdActorHandle {
    pub async fn identify(&self, job: SpeakerIdJob) {
        let _ = self.0.send(SpeakerIdCommand::Job(job)).await;
    }
}

pub struct SpeakerIdActor;

impl SpeakerIdActor {
    pub fn start(
        speaker_id: Arc<dyn SpeakerIdClient>,
        speaker_matcher: Arc<dyn SpeakerMatcher>,
        min_duration_ms: u64,
    ) -> SpeakerIdActorHandle {
        let (tx, mut rx) = mpsc::channel(SPEAKER_ID_CAPACITY);

        tokio::spawn(async move {
            while let Some(SpeakerIdCommand::Job(job)) = rx.recv().await {
                let speaker_id = speaker_id.clone();
                let speaker_matcher = speaker_matcher.clone();
                tokio::spawn(async move {
                    let start = std::time::Instant::now();
                    let embedding = match speaker_id.embed(&job.audio, job.session_id, job.turn_id).await {
                        Ok(e) => e,
                        Err(e) => {
                            error!(%job.session_id, %job.turn_id, error = %e, "speaker-id embedding failed");
                            let _ = job
                                .reply
                                .send(SessionEvent::Error {
                                    session_id: job.session_id,
                                    source: "speaker_id",
                                    message: e.to_string(),
                                })
                                .await;
                            return;
                        }
                    };

                    match speaker_matcher.identify(&embedding, job.session_id, job.turn_id).await {
                        Ok(speaker) => {
                            let latency_ms = start.elapsed().as_millis();
                            debug!(
                                %job.session_id,
                                %job.turn_id,
                                ?speaker,
                                latency_ms,
                                "speaker identified"
                            );

                            if speaker.role == SpeakerRole::User
                                && job.duration_ms >= min_duration_ms
                            {
                                if let Err(e) = speaker_matcher
                                    .accumulate(
                                        speaker.id,
                                        &embedding,
                                        job.session_id,
                                        job.turn_id,
                                    )
                                    .await
                                {
                                    error!(%job.session_id, %job.turn_id, error = %e, "speaker accumulate failed");
                                }
                            }

                            let _ = job
                                .reply
                                .send(SessionEvent::SpeakerMatch {
                                    session_id: job.session_id,
                                    segment_generation: job.segment_generation,
                                    speaker,
                                    latency_ms,
                                })
                                .await;
                        }
                        Err(e) => {
                            error!(%job.session_id, %job.turn_id, error = %e, "speaker matching failed");
                            let _ = job
                                .reply
                                .send(SessionEvent::Error {
                                    session_id: job.session_id,
                                    source: "speaker_match",
                                    message: e.to_string(),
                                })
                                .await;
                        }
                    }
                });
            }
            info!("speaker-id actor stopped");
        });

        SpeakerIdActorHandle(tx)
    }
}
