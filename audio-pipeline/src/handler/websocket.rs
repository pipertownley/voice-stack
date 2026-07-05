use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use futures::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::{broadcast, mpsc, Mutex};
use tracing::{debug, error, info};
use uuid::Uuid;

use crate::session::{
    agent_task, bytes_to_samples, segment_processor, vad_task, AudioEvent, PipelineEvent,
};
use crate::state::AppState;
use crate::vad::mock::MockVad;
use crate::vad::silero::SileroVad;

async fn stream_tts(
    text: String,
    url: String,
    voice: String,
    timeout_ms: u64,
    http: reqwest::Client,
    tts_tx: mpsc::UnboundedSender<Vec<u8>>,
    event_tx: broadcast::Sender<PipelineEvent>,
) {
    let tts_start = std::time::Instant::now();
    let body = json!({
        "input": text,
        "voice": voice,
        "response_format": "pcm",
        "stream": true,
    });
    match http
        .post(format!("{}/v1/audio/speech", url))
        .json(&body)
        .timeout(std::time::Duration::from_millis(timeout_ms))
        .send()
        .await
    {
        Ok(mut resp) => {
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                error!(%status, %body, "tts returned error");
            } else {
                let mut leftover: Option<u8> = None;
                let mut first = true;
                loop {
                    match resp.chunk().await {
                        Ok(Some(chunk)) => {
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
                        Ok(None) => break,
                        Err(e) => {
                            error!(error = %e, "tts chunk read failed");
                            break;
                        }
                    }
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
    let (mut _tts_tx, mut tts_rx) = mpsc::unbounded_channel::<Vec<u8>>();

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

    let tts_url = state.settings.tts.url.clone();
    let tts_voice = state.settings.tts.voice.clone();
    let tts_timeout_ms = state.settings.tts.timeout_ms;
    let tts_http = state.http_client.clone();

    let mut tts_handle: Option<tokio::task::JoinHandle<()>> = None;

    loop {
        while let Ok(event) = event_rx.try_recv() {
            match event {
                PipelineEvent::Interrupt => {
                    if let Some(h) = tts_handle.take() {
                        h.abort();
                    }
                    while tts_rx.try_recv().is_ok() {}
                    let _ = ws_sender
                        .send(Message::Text(r#"{"type":"interrupt"}"#.into()))
                        .await;
                }
                PipelineEvent::Transcript(ev) => {
                    let json = serde_json::to_string(&ev).unwrap_or_default();
                    let _ = ws_sender.send(Message::Text(json.into())).await;
                }
                PipelineEvent::AgentResponse { text, thinking, tool_calls, latency_ms, tts_first_ms, total_ms } => {
                    let resp_json = json!({
                        "text": text,
                        "thinking": thinking,
                        "tool_calls": tool_calls,
                        "latency_ms": latency_ms,
                        "tts_first_ms": tts_first_ms,
                        "total_ms": total_ms,
                    });
                    let _ = ws_sender
                        .send(Message::Text(resp_json.to_string().into()))
                        .await;

                    if !text.is_empty() {
                        if let Some(h) = tts_handle.take() {
                            h.abort();
                        }
                        while tts_rx.try_recv().is_ok() {}
                        let _ = ws_sender
                            .send(Message::Text(r#"{"type":"interrupt"}"#.into()))
                            .await;
                        let _ = ws_sender
                            .send(Message::Text(
                                r#"{"type":"tts_start","sample_rate":24000}"#.into(),
                            ))
                            .await;

                        let (new_tts_tx, new_tts_rx) = mpsc::unbounded_channel();
                        _tts_tx = new_tts_tx.clone();
                        tts_rx = new_tts_rx;
                        let ev_tx = event_tx.clone();
                        let url = tts_url.clone();
                        let voice = tts_voice.clone();
                        let http = tts_http.clone();
                        tts_handle = Some(tokio::spawn(async move {
                            stream_tts(text, url, voice, tts_timeout_ms, http, new_tts_tx, ev_tx)
                                .await;
                        }));
                    }
                }
                PipelineEvent::TtsFirstChunk { elapsed_ms } => {
                    let _ = ws_sender
                        .send(Message::Text(
                            json!({"type":"tts_first_byte","elapsed_ms":elapsed_ms}).to_string().into(),
                        ))
                        .await;
                }
                PipelineEvent::TtsEnded => {
                    tts_handle = None;
                    let _ = ws_sender
                        .send(Message::Text(r#"{"type":"tts_end"}"#.into()))
                        .await;
                }
            }
        }

        tokio::select! {
            msg = ws_receiver.next() => {
                match msg {
                    Some(Ok(Message::Binary(bytes))) => {
                        const MAX_FRAME_BYTES: usize = 2_097_152; // ~65s of 16kHz PCM
                        if bytes.len() > MAX_FRAME_BYTES {
                            error!(%session_id, len = bytes.len(), "frame too large, dropping");
                            break;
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
                        let _ = ws_sender.send(Message::Pong(data)).await;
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
            chunk = tts_rx.recv() => {
                match chunk {
                    Some(data) => {
                        if ws_sender.send(Message::Binary(data.into())).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
        }
    }

    if let Some(h) = tts_handle.take() {
        h.abort();
    }
    while tts_rx.try_recv().is_ok() {}
    info!(%session_id, "websocket disconnected");
}
