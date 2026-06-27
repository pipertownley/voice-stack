use std::sync::Arc;

use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use futures::{SinkExt, StreamExt};
use serde_json::json;
use tokio::sync::Mutex;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::{debug, error, info};
use uuid::Uuid;

use crate::config::SessionConfig;
use crate::session::Session;
use crate::state::AppState;
use crate::vad::mock::MockVad;
use crate::vad::silero::SileroVad;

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
    let session_settings: SessionConfig = state.settings.session.clone();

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

    let handle = Session::spawn(
        session_id,
        sample_rate,
        session_settings,
        vad,
        state.whisper.clone(),
        state.speaker_id.clone(),
        state.speaker_matcher.clone(),
        state.upstream.clone(),
    );

    let handle_tx = handle.tx.clone();
    let mut event_stream = UnboundedReceiverStream::new(handle.events);
    let (mut ws_sender, mut ws_receiver) = socket.split();

    let tts_url = state.settings.tts.url.clone();
    let tts_voice = state.settings.tts.voice.clone();
    let tts_lang = state.settings.tts.language.clone();
    let tts_timeout = state.settings.tts.timeout_ms;
    let http = state.http_client.clone();

    let send_tts = |text: String| {
        let url = tts_url.clone();
        let voice = tts_voice.clone();
        let lang = tts_lang.clone();
        let http = http.clone();
        async move {
            let body = json!({
                "model": "mistralai/Voxtral-4B-TTS-2603",
                "input": text,
                "voice": voice,
                "language": lang,
                "response_format": "pcm",
            });
            http.post(format!("{url}/v1/audio/speech"))
                .json(&body)
                .timeout(std::time::Duration::from_millis(tts_timeout))
                .send()
                .await
        }
    };

    // Phase 1: bidirectional — send audio in, receive events
    loop {
        tokio::select! {
            msg = ws_receiver.next() => {
                match msg {
                    Some(Ok(Message::Binary(bytes))) => {
                        let samples = bytes.chunks_exact(2)
                            .map(|c| i16::from_le_bytes([c[0], c[1]]))
                            .collect::<Vec<_>>();
                        if handle_tx.send(crate::session::AudioEvent::Chunk(samples)).is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) => {
                        info!(%session_id, "websocket close, draining session events");
                        let _ = handle_tx.send(crate::session::AudioEvent::Close);
                        break;
                    }
                    Some(Ok(Message::Text(_))) => {}
                    Some(Ok(Message::Ping(data))) => {
                        let _ = ws_sender.send(Message::Pong(data)).await;
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Err(e)) => {
                        error!(%session_id, error = %e, "websocket error");
                        let _ = handle_tx.send(crate::session::AudioEvent::Close);
                        break;
                    }
                    None => {
                        let _ = handle_tx.send(crate::session::AudioEvent::Close);
                        break;
                    }
                }
            }
            event = event_stream.next() => {
                match event {
                    Some(crate::session::SessionEvent::Transcript(ev)) => {
                        let json = serde_json::to_string(&ev).unwrap_or_default();
                        let _ = ws_sender.send(Message::Text(json.into())).await;
                    }
                    Some(crate::session::SessionEvent::Interrupt) => {
                        let _ = ws_sender.send(Message::Text(r#"{"type":"interrupt"}"#.into())).await;
                    }
                    Some(crate::session::SessionEvent::Response(ev)) => {
                        let json = serde_json::to_string(&ev).unwrap_or_default();
                        let _ = ws_sender.send(Message::Text(json.into())).await;
                        if !ev.text.is_empty() {
                            let tts_start = std::time::Instant::now();
                            match send_tts(ev.text).await {
                                Ok(resp) => {
                                    let fetch_ms = tts_start.elapsed().as_millis();
                                    match resp.bytes().await {
                                        Ok(pcm) => {
                                            let total_ms = tts_start.elapsed().as_millis();
                                            let pcm_len = pcm.len();
                                            debug!(
                                                fetch_ms,
                                                total_ms,
                                                pcm_bytes = pcm_len,
                                                "tts response"
                                            );
                                            let _ = ws_sender.send(Message::Binary(pcm.to_vec().into())).await;
                                        }
                                        Err(e) => error!(error = %e, "tts read failed"),
                                    }
                                }
                                Err(e) => error!(error = %e, "tts request failed"),
                            }
                        }
                    }
                    Some(crate::session::SessionEvent::Done) => break,
                    None => break,
                }
            }
        }
    }

    // Phase 2: session is closing — drain remaining events
    info!(%session_id, "draining remaining session events");
    while let Some(event) = event_stream.next().await {
        match event {
            crate::session::SessionEvent::Transcript(ev) => {
                let json = serde_json::to_string(&ev).unwrap_or_default();
                let _ = ws_sender.send(Message::Text(json.into())).await;
            }
            crate::session::SessionEvent::Interrupt => {
                let _ = ws_sender.send(Message::Text(r#"{"type":"interrupt"}"#.into())).await;
            }
            crate::session::SessionEvent::Response(ev) => {
                let json = serde_json::to_string(&ev).unwrap_or_default();
                let _ = ws_sender.send(Message::Text(json.into())).await;
                if !ev.text.is_empty() {
                    let tts_start = std::time::Instant::now();
                    match send_tts(ev.text).await {
                        Ok(resp) => {
                            let fetch_ms = tts_start.elapsed().as_millis();
                            match resp.bytes().await {
                                Ok(pcm) => {
                                    let total_ms = tts_start.elapsed().as_millis();
                                    let pcm_len = pcm.len();
                                    debug!(
                                        fetch_ms,
                                        total_ms,
                                        pcm_bytes = pcm_len,
                                        "tts response"
                                    );
                                    let _ = ws_sender.send(Message::Binary(pcm.to_vec().into())).await;
                                }
                                Err(e) => error!(error = %e, "tts read failed"),
                            }
                        }
                        Err(e) => error!(error = %e, "tts request failed"),
                    }
                }
            }
            crate::session::SessionEvent::Done => break,
        }
    }

    info!(%session_id, "websocket disconnected");
}

#[allow(dead_code)]
fn mk_close_frame(reason: &str) -> CloseFrame {
    CloseFrame {
        code: axum::extract::ws::close_code::NORMAL,
        reason: reason.to_owned().into(),
    }
}
