use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use futures::stream::{SplitSink, SplitStream};
use futures::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::{Mutex, broadcast, mpsc};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::session::{
    AGENT_CHANNEL_CAPACITY, AUDIO_CHANNEL_CAPACITY, AudioEvent, PipelineEvent,
    SEGMENT_CHANNEL_CAPACITY, SegmentWithAudio, TTS_CHANNEL_CAPACITY, WS_OUT_CHANNEL_CAPACITY,
    agent_task, bytes_to_samples, segment_processor, vad_task,
};
use crate::state::AppState;
use crate::upstream::SegmentResult;
use crate::vad::mock::MockVad;
use crate::vad::silero::SileroVad;

fn duration_ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

async fn stream_tts(
    text: String,
    tts_client: crate::tts::TtsClient,
    tts_tx: mpsc::Sender<Vec<u8>>,
    event_tx: broadcast::Sender<PipelineEvent>,
) {
    use futures::StreamExt;

    // TTS returns 24 kHz mono 16-bit PCM. Batch chunks up to ~0.2 s before
    // forwarding so the browser gets reasonably-sized frames without adding
    // much latency. The TTS server now emits the first chunk early, so a
    // large pipeline buffer is no longer needed.
    const SAMPLE_RATE: usize = 24000;
    const BYTES_PER_SAMPLE: usize = 2;
    const FLUSH_BYTES: usize = SAMPLE_RATE * BYTES_PER_SAMPLE / 5; // 0.2 s

    let tts_start = std::time::Instant::now();

    match tts_client.synthesize(&text).await {
        Ok(mut stream) => {
            let mut leftover: Option<u8> = None;
            let mut buffer = Vec::with_capacity(FLUSH_BYTES);
            let mut first = true;
            let mut chunks = 0u64;
            let mut total_bytes = 0u64;
            let mut emit_first_byte = |bytes: usize| {
                if std::mem::take(&mut first) {
                    let elapsed = duration_ms(tts_start.elapsed());
                    debug!(elapsed_ms = elapsed, bytes, "tts first byte");
                    let _ = event_tx.send(PipelineEvent::TtsFirstChunk {
                        elapsed_ms: elapsed,
                    });
                }
            };

            loop {
                match stream.next().await {
                    Some(Ok(chunk)) => {
                        debug!(bytes = chunk.len(), "tts chunk received");
                        chunks += 1;
                        total_bytes += u64::try_from(chunk.len()).unwrap_or(u64::MAX);

                        let mut aligned = Vec::with_capacity(chunk.len() + 1);
                        if let Some(lo) = leftover.take() {
                            aligned.push(lo);
                            aligned.extend_from_slice(&chunk);
                        } else {
                            aligned.extend_from_slice(&chunk);
                        }
                        if aligned.len() % 2 != 0 {
                            leftover = Some(aligned.pop().unwrap());
                        }
                        if aligned.is_empty() {
                            continue;
                        }
                        buffer.extend_from_slice(&aligned);

                        if buffer.len() >= FLUSH_BYTES {
                            debug!(bytes = buffer.len(), "tts flushing buffer");
                            emit_first_byte(buffer.len());
                            if tts_tx.send(std::mem::take(&mut buffer)).await.is_err() {
                                break;
                            }
                        }
                    }
                    Some(Err(e)) => {
                        error!(error = %e, "tts chunk read failed");
                        break;
                    }
                    None => break,
                }
            }

            // Flush any remainder, including a trailing odd byte.
            if let Some(lo) = leftover.take() {
                buffer.push(lo);
            }
            if !buffer.is_empty() {
                debug!(bytes = buffer.len(), "tts flushing remainder");
                emit_first_byte(buffer.len());
                let _ = tts_tx.send(buffer).await;
            }
            info!(chunks, total_bytes, "tts stream ended");
        }
        Err(e) => error!(error = %e, "tts request failed"),
    }
    drop(tts_tx);
    let _ = event_tx.send(PipelineEvent::TtsEnded);
}

pub async fn websocket_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

fn create_vad(
    state: &AppState,
    session_id: Uuid,
    sample_rate: u32,
) -> Option<Arc<Mutex<dyn crate::vad::Vad>>> {
    if state.settings.dev.use_mocks {
        Some(Arc::new(Mutex::new(MockVad::new(
            state.settings.vad.threshold,
            state.settings.vad.min_speech_duration_ms,
            state.settings.vad.min_silence_duration_ms,
            sample_rate,
        ))))
    } else {
        match SileroVad::new(
            &state.settings.vad.model_path,
            state.settings.vad.threshold,
            state.settings.vad.min_speech_duration_ms,
            state.settings.vad.min_silence_duration_ms,
            sample_rate,
        ) {
            Ok(vad) => Some(Arc::new(Mutex::new(vad))),
            Err(e) => {
                error!(%session_id, error = %e, "failed to create Silero VAD; closing websocket");
                None
            }
        }
    }
}

async fn run_writer_task(
    mut ws_sender: SplitSink<WebSocket, Message>,
    mut rx: mpsc::Receiver<Message>,
) {
    while let Some(msg) = rx.recv().await {
        if ws_sender.send(msg).await.is_err() {
            break;
        }
    }
}

async fn send_tts_start(ws_out_tx: &mpsc::Sender<Message>, generation: u64) {
    let _ = ws_out_tx
        .send(Message::Text(r#"{"type":"interrupt"}"#.into()))
        .await;
    let _ = ws_out_tx
        .send(Message::Text(
            json!({"type":"tts_start","sample_rate":24000,"gen":generation})
                .to_string()
                .into(),
        ))
        .await;
}

fn spawn_tts_pipeline(
    text: String,
    generation: u64,
    gen_ctr: Arc<AtomicU64>,
    ws_out_tx: &mpsc::Sender<Message>,
    tts_client: crate::tts::TtsClient,
    event_tx_for_tts: broadcast::Sender<PipelineEvent>,
) -> (tokio::task::JoinHandle<()>, tokio::task::JoinHandle<()>) {
    let (tts_tx, tts_rx) = mpsc::channel::<Vec<u8>>(TTS_CHANNEL_CAPACITY);
    let fwd_out = ws_out_tx.clone();
    let fwd_handle = tokio::spawn(async move {
        let mut rx: mpsc::Receiver<Vec<u8>> = tts_rx;
        while let Some(chunk) = rx.recv().await {
            if gen_ctr.load(Ordering::SeqCst) != generation {
                break;
            }
            if fwd_out.send(Message::Binary(chunk.into())).await.is_err() {
                break;
            }
        }
    });
    let tts_handle = tokio::spawn(async move {
        stream_tts(text, tts_client, tts_tx, event_tx_for_tts).await;
    });
    (fwd_handle, tts_handle)
}

async fn run_event_task(
    mut event_rx: broadcast::Receiver<PipelineEvent>,
    ws_out_tx: mpsc::Sender<Message>,
    tts_client: crate::tts::TtsClient,
    event_tx_for_tts: broadcast::Sender<PipelineEvent>,
) {
    let mut tts_handle: Option<tokio::task::JoinHandle<()>> = None;
    let mut fwd_handle: Option<tokio::task::JoinHandle<()>> = None;
    let gen_ctr = Arc::new(AtomicU64::new(0));
    let mut generation: u64 = 0;

    loop {
        match event_rx.recv().await {
            Ok(PipelineEvent::Interrupt) => {
                if let Some(h) = tts_handle.take() {
                    h.abort();
                }
                if let Some(f) = fwd_handle.take() {
                    f.abort();
                }
                let _ = ws_out_tx
                    .send(Message::Text(r#"{"type":"interrupt"}"#.into()))
                    .await;
            }
            Ok(PipelineEvent::Transcript(ev)) => {
                let json = serde_json::to_string(&ev).unwrap_or_default();
                let _ = ws_out_tx.send(Message::Text(json.into())).await;
            }
            Ok(PipelineEvent::AgentResponse {
                text,
                thinking,
                tool_calls,
                latency_ms,
                tts_first_ms,
                total_ms,
            }) => {
                let resp_json = json!({
                    "text": text,
                    "thinking": thinking,
                    "tool_calls": tool_calls,
                    "latency_ms": latency_ms,
                    "tts_first_ms": tts_first_ms,
                    "total_ms": total_ms,
                });
                let _ = ws_out_tx
                    .send(Message::Text(resp_json.to_string().into()))
                    .await;

                if !text.is_empty() {
                    if let Some(h) = tts_handle.take() {
                        h.abort();
                    }
                    if let Some(f) = fwd_handle.take() {
                        f.abort();
                    }
                    generation += 1;
                    gen_ctr.store(generation, Ordering::SeqCst);
                    send_tts_start(&ws_out_tx, generation).await;
                    let (fwd, tts) = spawn_tts_pipeline(
                        text,
                        generation,
                        gen_ctr.clone(),
                        &ws_out_tx,
                        tts_client.clone(),
                        event_tx_for_tts.clone(),
                    );
                    fwd_handle = Some(fwd);
                    tts_handle = Some(tts);
                }
            }
            Ok(PipelineEvent::TtsFirstChunk { elapsed_ms }) => {
                let _ = ws_out_tx
                    .send(Message::Text(
                        json!({"type":"tts_first_byte","elapsed_ms":elapsed_ms})
                            .to_string()
                            .into(),
                    ))
                    .await;
            }
            Ok(PipelineEvent::TtsEnded) => {
                fwd_handle = None;
                tts_handle = None;
                let _ = ws_out_tx
                    .send(Message::Text(r#"{"type":"tts_end"}"#.into()))
                    .await;
            }
            Err(broadcast::error::RecvError::Lagged(n)) => {
                warn!(skipped = n, "event task lagged");
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }

    if let Some(h) = tts_handle.take() {
        h.abort();
    }
    if let Some(f) = fwd_handle.take() {
        f.abort();
    }
}

async fn run_reader_loop(
    mut ws_receiver: SplitStream<WebSocket>,
    audio_tx: mpsc::Sender<AudioEvent>,
    ws_out_tx: mpsc::Sender<Message>,
    session_id: Uuid,
) {
    loop {
        let msg = {
            use futures::StreamExt;
            ws_receiver.next().await
        };
        match msg {
            Some(Ok(Message::Binary(bytes))) => {
                const MAX_FRAME_BYTES: usize = 2_097_152;
                if bytes.len() > MAX_FRAME_BYTES {
                    error!(%session_id, len = bytes.len(), "frame too large, dropping");
                    continue;
                }
                if bytes.len() % 2 != 0 {
                    warn!(%session_id, len = bytes.len(), "dropping odd-length audio frame");
                    continue;
                }
                let samples = bytes_to_samples(&bytes);
                debug!(%session_id, len = samples.len(), "audio chunk received");
                if audio_tx.send(AudioEvent::Chunk(samples)).await.is_err() {
                    break;
                }
            }
            Some(Ok(Message::Close(_))) => {
                info!(%session_id, "websocket close");
                let _ = audio_tx.send(AudioEvent::Close).await;
                break;
            }
            Some(Ok(Message::Ping(data))) => {
                let _ = ws_out_tx.send(Message::Pong(data)).await;
            }
            Some(Err(e)) => {
                error!(%session_id, error = %e, "websocket error");
                let _ = audio_tx.send(AudioEvent::Close).await;
                break;
            }
            None => {
                let _ = audio_tx.send(AudioEvent::Close).await;
                break;
            }
            _ => {}
        }
    }
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let session_id = Uuid::new_v4();
    info!(%session_id, "websocket connected");

    let sample_rate = state.settings.vad.sample_rate;
    let Some(vad) = create_vad(&state, session_id, sample_rate) else {
        return;
    };

    let (audio_tx, audio_rx) = mpsc::channel::<AudioEvent>(AUDIO_CHANNEL_CAPACITY);
    let (segment_tx, segment_rx) = mpsc::channel::<SegmentWithAudio>(SEGMENT_CHANNEL_CAPACITY);
    let (event_tx, _) = broadcast::channel(64);
    let (agent_tx, agent_rx) = mpsc::channel::<SegmentResult>(AGENT_CHANNEL_CAPACITY);
    let (ws_out_tx, ws_out_rx) = mpsc::channel::<Message>(WS_OUT_CHANNEL_CAPACITY);
    let (vad_reset_tx, vad_reset_rx) = mpsc::unbounded_channel();

    tokio::spawn(vad_task(
        audio_rx,
        vad_reset_rx,
        segment_tx,
        vad,
        sample_rate,
        state.settings.session.ring_buffer_seconds,
    ));

    tokio::spawn(segment_processor(
        segment_rx,
        agent_tx,
        crate::session::SegmentContext {
            event_tx: event_tx.clone(),
            vad_reset_tx,
            whisper: state.whisper.clone(),
            speaker_id: state.speaker_id.clone(),
            speaker_matcher: state.speaker_matcher.clone(),
            sample_rate,
            session_id,
            min_duration_ms: state.settings.embedding.min_duration_ms,
        },
    ));

    tokio::spawn(agent_task(
        agent_rx,
        event_tx.clone(),
        state.upstream.clone(),
    ));

    let event_rx = event_tx.subscribe();
    let (ws_sender, ws_receiver) = socket.split();
    let tts_client =
        crate::tts::TtsClient::new(state.http_client.clone(), state.settings.tts.clone());

    let writer_handle = tokio::spawn(run_writer_task(ws_sender, ws_out_rx));
    let event_handle = tokio::spawn(run_event_task(
        event_rx,
        ws_out_tx.clone(),
        tts_client,
        event_tx.clone(),
    ));

    let reader_tx = ws_out_tx.clone();
    run_reader_loop(ws_receiver, audio_tx, reader_tx, session_id).await;

    drop(ws_out_tx);
    let _ = event_handle.await;
    let _ = writer_handle.await;
    info!(%session_id, "websocket disconnected");
}
