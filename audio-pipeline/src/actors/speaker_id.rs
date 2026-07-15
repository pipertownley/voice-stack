use std::sync::Arc;

use tokio::sync::mpsc;
use tracing::{debug, error, info};
use uuid::Uuid;

use crate::session::SessionEvent;
use crate::speaker_id::VoiceIdentityClient;

const SPEAKER_ID_CAPACITY: usize = 32;

#[derive(Debug)]
pub struct SpeakerIdJob {
    pub session_id: Uuid,
    pub turn_id: Uuid,
    pub segment_generation: u64,
    pub audio: Arc<[i16]>,
    /// Continuity hint: the speaker the session was already talking to.
    pub current_speaker: Option<Uuid>,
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
    pub fn start(voice_identity: Arc<dyn VoiceIdentityClient>) -> SpeakerIdActorHandle {
        let (tx, mut rx) = mpsc::channel(SPEAKER_ID_CAPACITY);

        tokio::spawn(async move {
            while let Some(SpeakerIdCommand::Job(job)) = rx.recv().await {
                let voice_identity = voice_identity.clone();
                tokio::spawn(async move {
                    let start = std::time::Instant::now();
                    match voice_identity
                        .identify(&job.audio, job.session_id, job.turn_id, job.current_speaker)
                        .await
                    {
                        Ok(speaker) => {
                            let latency_ms = start.elapsed().as_millis();
                            debug!(
                                %job.session_id,
                                %job.turn_id,
                                ?speaker,
                                latency_ms,
                                "speaker identified"
                            );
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
                            error!(%job.session_id, %job.turn_id, error = %e, "speaker identification failed");
                            let _ = job
                                .reply
                                .send(SessionEvent::Error {
                                    session_id: job.session_id,
                                    source: "speaker_id",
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
