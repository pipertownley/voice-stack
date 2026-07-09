use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use futures::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::{broadcast, mpsc, Mutex};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::session::{
    agent_task, bytes_to_samples, segment_processor, vad_task, AudioEvent, PipelineEvent,
};
use crate::state::AppState;
use crate::vad::mock::MockVad;
use crate::vad::silero::SileroVad;

async fn stream_tts(
    text: String,
    tts_client: crate::tts::TtsClient,
    tts_tx: mpsc::UnboundedSender<Vec<u8>>,
    event_tx: broadcast::Sender<PipelineEvent>,
) {
    use futures::StreamExt;
    let tts_start = std::time::Instant::now();
    match tts_client.synthesize(&text).await {
        Ok(mut stream) => {
            let mut leftover: Option<u8> = None;
            let mut first = true;
            loop {
                match stream.next().await {
                    Some(Ok(chunk)) => {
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
                        if !aligned.is_empty() {
                            if first {
                                first = false;
                                let _ = event_tx.send(PipelineEvent::TtsFirstChunk {
                                    elapsed_ms: tts_start.elapsed().as_millis() as u64,
                                });
                            }
                            if tts_tx.send(aligned).is_err() {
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
        }
        Err(e) => error!(error = %e, "tts request failed"),
    }
    let _ = event_tx.send(PipelineEvent::TtsEnded);
}

pub async fn websocket_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let session_id = Uuid::new_v4();
    info!(%session_id, "websocket connected");

    let sample_rate = state.settings.vad.sample_rate;

    let vad: Arc<Mutex<dyn crate::vad::Vad>> = if state.settings.dev.use_mocks {
        Arc::new(Mutex::new(MockVad::new(
            state.settings.vad.threshold,
            state.settings.vad.min_speech_duration_ms,
            state.settings.vad.min_silence_duration_ms,
            sample_rate,
        )))
    } else {
        match SileroVad::new(
            &state.settings.vad.model_path,
            state.settings.vad.threshold,
            state.settings.vad.min_speech_duration_ms,
            state.settings.vad.min_silence_duration_ms,
            sample_rate,
        ) {
            Ok(vad) => Arc::new(Mutex::new(vad)),
            Err(e) => {
                error!(%session_id, error = %e, "failed to create Silero VAD; closing websocket");
                return;
            }
        }
    };

    let (audio_tx, audio_rx) = mpsc::unbounded_channel();
    let (segment_tx, segment_rx) = mpsc::unbounded_channel();
    let (event_tx, _) = broadcast::channel(64);
    let (agent_tx, agent_rx) = mpsc::unbounded_channel();
    let (ws_out_tx, ws_out_rx) = mpsc::unbounded_channel::<Message>();

    tokio::spawn(vad_task(
        audio_rx,
        segment_tx,
        vad,
        sample_rate,
        state.settings.session.ring_buffer_seconds,
    ));

    tokio::spawn(segment_processor(
        segment_rx,
        event_tx.clone(),
        agent_tx,
        state.whisper.clone(),
        state.speaker_id.clone(),
        state.speaker_matcher.clone(),
        sample_rate,
        session_id,
        state.settings.embedding.min_duration_ms,
    ));

    tokio::spawn(agent_task(
        agent_rx,
        event_tx.clone(),
        state.upstream.clone(),
    ));

    let mut event_rx = event_tx.subscribe();
    let (mut ws_sender, mut ws_receiver) = socket.split();

    let tts_client = crate::tts::TtsClient::new(
        state.http_client.clone(),
        state.settings.tts.clone(),
    );

    // ── ws writer task ──────────────────────────────────────────
    let writer_handle = tokio::spawn(async move {
        let mut rx = ws_out_rx;
        while let Some(msg) = rx.recv().await {
            if ws_sender.send(msg).await.is_err() {
                break;
            }
        }
    });

    // ── event task ──────────────────────────────────────────────
    let event_tx_for_tts = event_tx.clone();
    let ws_out_events = ws_out_tx.clone();
    let event_handle = tokio::spawn(async move {
        let ws_out_tx = ws_out_events;
        let mut tts_handle: Option<tokio::task::JoinHandle<()>> = None;
        let mut fwd_handle: Option<tokio::task::JoinHandle<()>> = None;

        loop {
            match event_rx.recv().await {
                Ok(PipelineEvent::Interrupt) => {
                    if let Some(h) = tts_handle.take() {
                        h.abort();
                    }
                    if let Some(f) = fwd_handle.take() {
                        f.abort();
                    }
                    let _ = ws_out_tx.send(Message::Text(r#"{"type":"interrupt"}"#.into()));
                }
                Ok(PipelineEvent::Transcript(ev)) => {
                    let json = serde_json::to_string(&ev).unwrap_or_default();
                    let _ = ws_out_tx.send(Message::Text(json.into()));
                }
                Ok(PipelineEvent::AgentResponse { text, thinking, tool_calls, latency_ms, tts_first_ms, total_ms }) => {
                    let resp_json = json!({
                        "text": text,
                        "thinking": thinking,
                        "tool_calls": tool_calls,
                        "latency_ms": latency_ms,
                        "tts_first_ms": tts_first_ms,
                        "total_ms": total_ms,
                    });
                    let _ = ws_out_tx.send(Message::Text(resp_json.to_string().into()));

                    if !text.is_empty() {
                        if let Some(h) = tts_handle.take() {
                            h.abort();
                        }
                        if let Some(f) = fwd_handle.take() {
                            f.abort();
                        }
                        let _ = ws_out_tx.send(Message::Text(r#"{"type":"interrupt"}"#.into()));
                        let _ = ws_out_tx.send(Message::Text(
                            r#"{"type":"tts_start","sample_rate":24000}"#.into(),
                        ));

                        let (tts_tx, tts_rx) = mpsc::unbounded_channel();
                        let fwd_out = ws_out_tx.clone();
                        fwd_handle = Some(tokio::spawn(async move {
                            let mut rx: mpsc::UnboundedReceiver<Vec<u8>> = tts_rx;
                            while let Some(chunk) = rx.recv().await {
                                if fwd_out.send(Message::Binary(chunk.into())).is_err() {
                                    break;
                                }
                            }
                        }));

                        let client = tts_client.clone();
                        let ev_tx = event_tx_for_tts.clone();
                        tts_handle = Some(tokio::spawn(async move {
                            stream_tts(text, client, tts_tx, ev_tx).await;
                        }));
                    }
                }
                Ok(PipelineEvent::TtsFirstChunk { elapsed_ms }) => {
                    let _ = ws_out_tx.send(Message::Text(
                        json!({"type":"tts_first_byte","elapsed_ms":elapsed_ms}).to_string().into(),
                    ));
                }
                Ok(PipelineEvent::TtsEnded) => {
                    fwd_handle = None;
                    tts_handle = None;
                    let _ = ws_out_tx.send(Message::Text(r#"{"type":"tts_end"}"#.into()));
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
    });

    // ── reader (main function body) ─────────────────────────────
    let reader_tx = ws_out_tx.clone();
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
                let samples = bytes_to_samples(bytes.to_vec());
                debug!(%session_id, len = samples.len(), "audio chunk received");
                if audio_tx.send(AudioEvent::Chunk(samples)).is_err() {
                    break;
                }
            }
            Some(Ok(Message::Close(_))) => {
                info!(%session_id, "websocket close");
                let _ = audio_tx.send(AudioEvent::Close);
                break;
            }
            Some(Ok(Message::Ping(data))) => {
                let _ = reader_tx.send(Message::Pong(data));
            }
            Some(Err(e)) => {
                error!(%session_id, error = %e, "websocket error");
                let _ = audio_tx.send(AudioEvent::Close);
                break;
            }
            None => {
                let _ = audio_tx.send(AudioEvent::Close);
                break;
            }
            _ => {}
        }
    }

    drop(reader_tx);
    drop(ws_out_tx);
    let _ = event_handle.await;
    let _ = writer_handle.await;
    info!(%session_id, "websocket disconnected");
}
