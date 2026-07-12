use std::sync::Arc;

use tokio::sync::mpsc;
use tracing::{error, info};
use uuid::Uuid;

use crate::session::SessionEvent;
use crate::whisper::WhisperClient;

const ASR_CAPACITY: usize = 32;

#[derive(Debug)]
pub struct AsrJob {
    pub session_id: Uuid,
    pub turn_id: Uuid,
    pub segment_generation: u64,
    pub audio: Arc<[i16]>,
    pub sample_rate: u32,
    pub reply: mpsc::Sender<SessionEvent>,
}

#[derive(Debug)]
pub enum AsrCommand {
    Job(AsrJob),
}

#[derive(Clone)]
pub struct AsrActorHandle(mpsc::Sender<AsrCommand>);

impl AsrActorHandle {
    pub async fn transcribe(&self, job: AsrJob) {
        let _ = self.0.send(AsrCommand::Job(job)).await;
    }
}

pub struct AsrActor;

impl AsrActor {
    pub fn start(whisper: Arc<dyn WhisperClient>) -> AsrActorHandle {
        let (tx, mut rx) = mpsc::channel(ASR_CAPACITY);

        tokio::spawn(async move {
            while let Some(AsrCommand::Job(job)) = rx.recv().await {
                let whisper = whisper.clone();
                tokio::spawn(async move {
                    let start = std::time::Instant::now();
                    let padded = pad_audio(&job.audio, job.sample_rate);

                    match whisper.transcribe(&padded, job.sample_rate, job.session_id, job.turn_id).await {
                        Ok(transcript) => {
                            let latency_ms = start.elapsed().as_millis();
                            let duration_ms = u64::try_from(job.audio.len())
                                .unwrap_or(u64::MAX)
                                .saturating_mul(1000)
                                .checked_div(u64::from(job.sample_rate))
                                .unwrap_or(u64::MAX);
                            info!(
                                %job.session_id,
                                %job.turn_id,
                                segment_generation = job.segment_generation,
                                latency_ms,
                                duration_ms,
                                text = %transcript.text,
                                no_speech_prob = ?transcript.no_speech_prob,
                                avg_logprob = ?transcript.avg_logprob,
                                compression_ratio = ?transcript.compression_ratio,
                                "asr completed"
                            );
                            let _ = job
                                .reply
                                .send(SessionEvent::AsrResult {
                                    session_id: job.session_id,
                                    segment_generation: job.segment_generation,
                                    transcript,
                                    latency_ms,
                                })
                                .await;
                        }
                        Err(e) => {
                            error!(%job.session_id, %job.turn_id, error = %e, "asr failed");
                            let _ = job
                                .reply
                                .send(SessionEvent::Error {
                                    session_id: job.session_id,
                                    source: "asr",
                                    message: e.to_string(),
                                })
                                .await;
                        }
                    }
                });
            }
            info!("asr actor stopped");
        });

        AsrActorHandle(tx)
    }
}

fn pad_audio(audio: &[i16], sample_rate: u32) -> Vec<i16> {
    let pad_len = usize::try_from(u64::from(sample_rate) * 2 / 10).unwrap_or(usize::MAX);
    let mut padded = Vec::with_capacity(pad_len * 2 + audio.len());
    padded.resize(pad_len, 0i16);
    padded.extend_from_slice(audio);
    padded.resize(padded.len() + pad_len, 0i16);
    padded
}
