use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::{Mutex, mpsc};
use tokio::task;
use tracing::{debug, error, info, trace, warn};
use uuid::Uuid;

use crate::config::{DevConfig, VadConfig};
use crate::session::{SampleBuffer, SessionEvent};
use crate::vad::mock::MockVad;
use crate::vad::silero::SileroVad;
use crate::vad::{Vad, VadSegment};

const VAD_COMMAND_CAPACITY: usize = 256;

#[derive(Debug)]
pub enum VadCommand {
    AddSession {
        session_id: Uuid,
        sample_rate: u32,
        audio_in_ring_ms: u32,
        segment_tx: mpsc::Sender<SessionEvent>,
        result_tx: tokio::sync::oneshot::Sender<anyhow::Result<()>>,
    },
    RemoveSession {
        session_id: Uuid,
    },
    ResetSession {
        session_id: Uuid,
    },
    Audio {
        session_id: Uuid,
        samples: Vec<i16>,
    },
}

#[derive(Clone)]
pub struct VadActorHandle(mpsc::Sender<VadCommand>);

impl VadActorHandle {
    /// Add a session to the shared VAD actor.
    ///
    /// # Errors
    ///
    /// Returns an error if the VAD session cannot be created (for example, if
    /// the Silero ONNX model fails to initialise for this sample rate).
    pub async fn add_session(
        &self,
        session_id: Uuid,
        sample_rate: u32,
        audio_in_ring_ms: u32,
        segment_tx: mpsc::Sender<SessionEvent>,
    ) -> anyhow::Result<()> {
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();
        let _ = self
            .0
            .send(VadCommand::AddSession {
                session_id,
                sample_rate,
                audio_in_ring_ms,
                segment_tx,
                result_tx,
            })
            .await;
        result_rx.await.unwrap_or_else(|_| {
            Err(anyhow::anyhow!("vad actor dropped before add_session result"))
        })
    }

    pub async fn remove_session(&self, session_id: Uuid) {
        let _ = self.0.send(VadCommand::RemoveSession { session_id }).await;
    }

    pub async fn reset_session(&self, session_id: Uuid) {
        let _ = self.0.send(VadCommand::ResetSession { session_id }).await;
    }

    pub async fn send_audio(&self, session_id: Uuid, samples: Vec<i16>) {
        let _ = self.0.send(VadCommand::Audio { session_id, samples }).await;
    }
}

struct VadSession {
    vad: Arc<Mutex<dyn Vad>>,
    buffer: SampleBuffer,
    sample_rate: u32,
    segment_tx: mpsc::Sender<SessionEvent>,
}

pub struct VadActor;

impl VadActor {
    /// Start the shared VAD actor. The ONNX model is loaded once here.
    ///
    /// # Errors
    ///
    /// Returns an error if the Silero ONNX session cannot be created.
    pub fn start(config: VadConfig, dev: DevConfig) -> anyhow::Result<VadActorHandle> {
        let (tx, rx) = mpsc::channel(VAD_COMMAND_CAPACITY);

        let session = if dev.use_mocks {
            None
        } else {
            Some(Arc::new(tokio::sync::Mutex::new(
                ort::session::Session::builder()?
                    .commit_from_file(&config.model_path)
                    .map_err(|e| anyhow::anyhow!("failed to load Silero VAD model: {e}"))?,
            )))
        };

        tokio::spawn(run(rx, session, config, dev));
        Ok(VadActorHandle(tx))
    }
}

async fn run(
    mut rx: mpsc::Receiver<VadCommand>,
    session: Option<Arc<tokio::sync::Mutex<ort::session::Session>>>,
    config: VadConfig,
    dev: DevConfig,
) {
    let mut sessions: HashMap<Uuid, VadSession> = HashMap::new();

    while let Some(cmd) = rx.recv().await {
        match cmd {
            VadCommand::AddSession {
                session_id,
                sample_rate,
                audio_in_ring_ms,
                segment_tx,
                result_tx,
            } => {
                handle_add_session(
                    &mut sessions,
                    session.clone(),
                    &config,
                    &dev,
                    AddSessionCtx {
                        session_id,
                        sample_rate,
                        audio_in_ring_ms,
                        segment_tx,
                        result_tx,
                    },
                );
            }
            VadCommand::RemoveSession { session_id } => {
                sessions.remove(&session_id);
                info!(%session_id, "vad session removed");
            }
            VadCommand::ResetSession { session_id } => {
                handle_reset_session(&sessions, session_id).await;
            }
            VadCommand::Audio {
                session_id,
                samples,
            } => {
                handle_audio(&mut sessions, session_id, samples).await;
            }
        }
    }

    info!("vad actor stopped");
}

struct AddSessionCtx {
    session_id: Uuid,
    sample_rate: u32,
    audio_in_ring_ms: u32,
    segment_tx: mpsc::Sender<SessionEvent>,
    result_tx: tokio::sync::oneshot::Sender<anyhow::Result<()>>,
}

fn handle_add_session(
    sessions: &mut HashMap<Uuid, VadSession>,
    shared_session: Option<Arc<tokio::sync::Mutex<ort::session::Session>>>,
    config: &VadConfig,
    dev: &DevConfig,
    ctx: AddSessionCtx,
) {
    let AddSessionCtx {
        session_id,
        sample_rate,
        audio_in_ring_ms,
        segment_tx,
        result_tx,
    } = ctx;

    let result = create_vad_for_session(shared_session, config, dev, sample_rate);

    match result {
        Ok(vad) => {
            sessions.insert(
                session_id,
                VadSession {
                    vad,
                    buffer: SampleBuffer::with_capacity_ms(sample_rate, audio_in_ring_ms),
                    sample_rate,
                    segment_tx,
                },
            );
            info!(%session_id, sample_rate, "vad session added");
            let _ = result_tx.send(Ok(()));
        }
        Err(e) => {
            error!(%session_id, error = %e, "failed to create VAD session");
            let _ = result_tx.send(Err(e));
        }
    }
}

fn create_vad_for_session(
    shared_session: Option<Arc<tokio::sync::Mutex<ort::session::Session>>>,
    config: &VadConfig,
    dev: &DevConfig,
    sample_rate: u32,
) -> anyhow::Result<Arc<Mutex<dyn Vad>>> {
    if dev.use_mocks {
        Ok(Arc::new(Mutex::new(MockVad::new(
            config.threshold,
            config.min_speech_duration_ms,
            config.min_silence_duration_ms,
            sample_rate,
        ))))
    } else if let Some(shared) = shared_session {
        Ok(Arc::new(Mutex::new(SileroVad::from_session(
            shared,
            config.threshold,
            config.min_speech_duration_ms,
            config.min_silence_duration_ms,
            sample_rate,
        )?)))
    } else {
        Err(anyhow::anyhow!("no shared VAD session available"))
    }
}

async fn handle_reset_session(
    sessions: &HashMap<Uuid, VadSession>,
    session_id: Uuid,
) {
    if let Some(s) = sessions.get(&session_id) {
        let vad = s.vad.clone();
        if let Err(e) = task::spawn_blocking(move || {
            vad.blocking_lock().reset_speech();
        })
        .await
        {
            warn!(%session_id, error = %e, "vad reset task panicked");
        }
    }
}

async fn handle_audio(
    sessions: &mut HashMap<Uuid, VadSession>,
    session_id: Uuid,
    samples: Vec<i16>,
) {
    let Some(sample_rate) = sessions.get(&session_id).map(|s| s.sample_rate) else {
        trace!(%session_id, "audio for unknown vad session");
        return;
    };

    if let Some(s) = sessions.get_mut(&session_id) {
        s.buffer.extend(&samples);
    }

    let vad = sessions
        .get(&session_id)
        .map(|s| s.vad.clone())
        .expect("session exists");

    debug!(%session_id, num_samples = samples.len(), "vad processing chunk");

    let segments = match task::spawn_blocking(move || {
        vad.blocking_lock()
            .process(&samples, sample_rate)
            .unwrap_or_else(|e| {
                warn!(%session_id, error = %e, "vad processing failed");
                Vec::new()
            })
    })
    .await
    {
        Ok(segs) => segs,
        Err(e) => {
            warn!(%session_id, error = %e, "vad processing task panicked");
            return;
        }
    };

    debug!(%session_id, num_segments = segments.len(), "vad processed chunk");

    let mut to_send: Vec<(VadSegment, Arc<[i16]>)> = Vec::new();
    let mut last_end = 0usize;
    if let Some(s) = sessions.get(&session_id) {
        for segment in &segments {
            if let Some(audio) = s.buffer.get_range(segment.start_sample, segment.end_sample) {
                to_send.push((*segment, audio.to_vec().into()));
                last_end = segment.end_sample;
            } else {
                warn!(
                    %session_id,
                    start_sample = segment.start_sample,
                    end_sample = segment.end_sample,
                    base = s.buffer.base(),
                    "segment audio dropped from ring buffer"
                );
            }
        }
    }

    let segment_tx = sessions
        .get(&session_id)
        .map(|s| s.segment_tx.clone());

    if let Some(segment_tx) = segment_tx {
        for (segment, audio) in to_send {
            if segment_tx
                .send(SessionEvent::Segment { segment, audio })
                .await
                .is_err()
            {
                break;
            }
        }
    }

    if last_end > 0 {
        if let Some(s) = sessions.get_mut(&session_id) {
            s.buffer.truncate_before(last_end);
        }
    }
}
