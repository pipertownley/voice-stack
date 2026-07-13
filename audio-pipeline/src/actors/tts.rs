use bytes::Bytes;
use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, trace};
use uuid::Uuid;

use crate::config::TtsConfig;
use crate::session::{SessionEvent, TtsOutput};
use crate::tts::TtsClient;

const TTS_CAPACITY: usize = 16;

#[derive(Debug)]
pub struct TtsJob {
    pub session_id: Uuid,
    pub turn_id: Uuid,
    pub generation: u64,
    pub text: String,
    /// Optional per-job voice override from the selected agent profile.
    pub voice: Option<String>,
    pub tts_out_tx: mpsc::Sender<TtsOutput>,
    pub reply: mpsc::Sender<SessionEvent>,
    pub cancel: CancellationToken,
}

/// Synthesizes a turn from a channel of sentence chunks, in order, so audio
/// can start while the agent is still generating text.
#[derive(Debug)]
pub struct TtsStreamJob {
    pub session_id: Uuid,
    pub turn_id: Uuid,
    pub generation: u64,
    /// Sentence chunks, in playback order. Closing the channel ends the turn.
    pub text_rx: mpsc::Receiver<String>,
    /// Optional per-job voice override from the selected agent profile.
    pub voice: Option<String>,
    pub tts_out_tx: mpsc::Sender<TtsOutput>,
    pub reply: mpsc::Sender<SessionEvent>,
    pub cancel: CancellationToken,
}

#[derive(Debug)]
pub enum TtsCommand {
    Job(TtsJob),
    Stream(TtsStreamJob),
}

#[derive(Clone)]
pub struct TtsActorHandle(mpsc::Sender<TtsCommand>);

impl TtsActorHandle {
    pub async fn synthesize(&self, job: TtsJob) {
        let _ = self.0.send(TtsCommand::Job(job)).await;
    }

    pub async fn synthesize_stream(&self, job: TtsStreamJob) {
        let _ = self.0.send(TtsCommand::Stream(job)).await;
    }
}

pub struct TtsActor;

impl TtsActor {
    #[must_use]
    pub fn start(http_client: reqwest::Client, config: &TtsConfig) -> TtsActorHandle {
        let (tx, mut rx) = mpsc::channel(TTS_CAPACITY);
        let client = TtsClient::new(http_client, config.clone());
        let flush_bytes = if config.flush_ms == 0 {
            0
        } else {
            (24_000u64 * 2 * config.flush_ms / 1000) as usize
        };
        let initial_buffer_bytes = if config.initial_buffer_ms == 0 {
            0
        } else {
            (24_000u64 * 2 * config.initial_buffer_ms / 1000) as usize
        };

        tokio::spawn(async move {
            while let Some(command) = rx.recv().await {
                match command {
                    TtsCommand::Job(job) => {
                        tokio::spawn(stream_one(
                            client.clone(),
                            job,
                            flush_bytes,
                            initial_buffer_bytes,
                        ));
                    }
                    TtsCommand::Stream(job) => {
                        tokio::spawn(stream_many(
                            client.clone(),
                            job,
                            flush_bytes,
                            initial_buffer_bytes,
                        ));
                    }
                }
            }
            info!("tts actor stopped");
        });

        TtsActorHandle(tx)
    }
}

/// First-byte / initial-buffer state shared across all sentences of one turn.
struct EmitState {
    first: bool,
    first_send_done: bool,
    tts_start: std::time::Instant,
}

impl EmitState {
    fn new() -> Self {
        Self {
            first: true,
            first_send_done: false,
            tts_start: std::time::Instant::now(),
        }
    }
}

async fn stream_one(
    client: TtsClient,
    job: TtsJob,
    flush_bytes: usize,
    initial_buffer_bytes: usize,
) {
    let mut emit = EmitState::new();
    stream_sentence(&client, &job, flush_bytes, initial_buffer_bytes, &mut emit).await;
    let _ = job
        .tts_out_tx
        .send(TtsOutput::End {
            generation: job.generation,
        })
        .await;
}

/// Consume sentence chunks in order, synthesizing each one; a single `End`
/// is emitted when the sentence channel closes. Sequential requests keep
/// audio ordered and avoid concurrent load on the TTS server.
async fn stream_many(
    client: TtsClient,
    mut job: TtsStreamJob,
    flush_bytes: usize,
    initial_buffer_bytes: usize,
) {
    let mut emit = EmitState::new();
    let mut sentences = 0u64;
    loop {
        let sentence = tokio::select! {
            () = job.cancel.cancelled() => {
                debug!(%job.session_id, %job.turn_id, "tts sentence stream cancelled");
                break;
            }
            sentence = job.text_rx.recv() => sentence,
        };
        let Some(sentence) = sentence else { break };
        sentences += 1;

        let sentence_job = TtsJob {
            session_id: job.session_id,
            turn_id: job.turn_id,
            generation: job.generation,
            text: sentence,
            voice: job.voice.clone(),
            tts_out_tx: job.tts_out_tx.clone(),
            reply: job.reply.clone(),
            cancel: job.cancel.clone(),
        };
        if !stream_sentence(&client, &sentence_job, flush_bytes, initial_buffer_bytes, &mut emit)
            .await
        {
            break;
        }
    }
    debug!(%job.session_id, %job.turn_id, sentences, "tts turn ended");
    let _ = job
        .tts_out_tx
        .send(TtsOutput::End {
            generation: job.generation,
        })
        .await;
}

/// Synthesize one piece of text, forwarding audio as it arrives. Returns false
/// when the turn should stop (cancelled, request failed, or channel closed).
async fn stream_sentence(
    client: &TtsClient,
    job: &TtsJob,
    flush_bytes: usize,
    initial_buffer_bytes: usize,
    emit: &mut EmitState,
) -> bool {
    let session_id = job.session_id;
    let turn_id = job.turn_id;

    let Some(mut stream) = request_stream(client, job).await else {
        return false;
    };

    let mut buffer: Vec<u8> = Vec::new();
    let mut leftover: Option<u8> = None;
    let mut chunks = 0u64;
    let mut total_bytes = 0u64;
    let mut last_chunk_time = std::time::Instant::now();
    let mut ok = true;

    loop {
        let chunk = tokio::select! {
            () = job.cancel.cancelled() => {
                debug!(%session_id, %turn_id, "tts stream cancelled");
                ok = false;
                break;
            }
            chunk = stream.next() => chunk,
        };

        match chunk {
            Some(Ok(chunk)) => {
                let now = std::time::Instant::now();
                trace!(%session_id, %turn_id, bytes = chunk.len(), ms_since_last = (now - last_chunk_time).as_millis(), "tts chunk");
                last_chunk_time = now;
                chunks += 1;
                total_bytes += u64::try_from(chunk.len()).unwrap_or(u64::MAX);

                let aligned = align_bytes(&chunk, &mut leftover);
                if aligned.is_empty() {
                    continue;
                }

                if flush_bytes == 0 {
                    emit_first_byte(emit, job, aligned.len());
                    if send_audio(job, aligned).await.is_err() {
                        ok = false;
                        break;
                    }
                } else {
                    buffer.extend_from_slice(&aligned);
                    let threshold = if emit.first_send_done {
                        flush_bytes
                    } else {
                        initial_buffer_bytes.max(flush_bytes)
                    };
                    if buffer.len() >= threshold {
                        emit_first_byte(emit, job, buffer.len());
                        if send_audio(job, std::mem::take(&mut buffer)).await.is_err() {
                            ok = false;
                            break;
                        }
                        emit.first_send_done = true;
                    }
                }
            }
            Some(Err(e)) => {
                error!(%session_id, %turn_id, error = %e, "tts chunk read failed");
                let _ = job
                    .reply
                    .send(SessionEvent::Error {
                        session_id,
                        source: "tts",
                        message: e.to_string(),
                    })
                    .await;
                ok = false;
                break;
            }
            None => break,
        }
    }

    flush_remaining(job, flush_bytes, &mut buffer, &mut leftover, emit).await;

    debug!(%session_id, %turn_id, chunks, total_bytes, "tts stream ended");
    ok
}

async fn send_audio(job: &TtsJob, bytes: Vec<u8>) -> Result<(), mpsc::error::SendError<TtsOutput>> {
    job.tts_out_tx
        .send(TtsOutput::Audio {
            generation: job.generation,
            bytes,
        })
        .await
}

async fn request_stream(
    client: &TtsClient,
    job: &TtsJob,
) -> Option<std::pin::Pin<Box<dyn futures::Stream<Item = anyhow::Result<Bytes>> + Send>>> {
    match tokio::select! {
        () = job.cancel.cancelled() => {
            debug!(%job.session_id, %job.turn_id, "tts cancelled before request");
            None
        }
        res = client.synthesize(&job.text, job.voice.as_deref(), job.session_id, job.turn_id) => Some(res),
    } {
        Some(Ok(s)) => Some(s),
        Some(Err(e)) => {
            error!(%job.session_id, %job.turn_id, error = %e, "tts request failed");
            let _ = job
                .reply
                .send(SessionEvent::Error {
                    session_id: job.session_id,
                    source: "tts",
                    message: e.to_string(),
                })
                .await;
            None
        }
        None => None,
    }
}

async fn flush_remaining(
    job: &TtsJob,
    flush_bytes: usize,
    buffer: &mut Vec<u8>,
    leftover: &mut Option<u8>,
    emit: &mut EmitState,
) {
    if flush_bytes != 0 {
        if let Some(lo) = leftover.take() {
            buffer.push(lo);
        }
        if !buffer.is_empty() {
            emit_first_byte(emit, job, buffer.len());
            let _ = send_audio(job, std::mem::take(buffer)).await;
        }
    } else {
        let _ = leftover.take();
    }
}

fn emit_first_byte(emit: &mut EmitState, job: &TtsJob, bytes: usize) {
    if std::mem::take(&mut emit.first) {
        let elapsed_ms = emit.tts_start.elapsed().as_millis();
        debug!(%job.session_id, %job.turn_id, elapsed_ms, bytes, "tts first byte");
        let _ = job.tts_out_tx.try_send(TtsOutput::FirstByte {
            generation: job.generation,
            elapsed_ms,
        });
    }
}

fn align_bytes(chunk: &Bytes, leftover: &mut Option<u8>) -> Vec<u8> {
    let mut aligned = Vec::with_capacity(chunk.len() + 1);
    if let Some(lo) = leftover.take() {
        aligned.push(lo);
    }
    aligned.extend_from_slice(chunk);
    if aligned.len() % 2 != 0 {
        *leftover = Some(aligned.pop().unwrap());
    }
    aligned
}
