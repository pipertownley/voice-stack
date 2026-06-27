use std::sync::Arc;

use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use tokio::sync::Mutex;
use tracing::{error, info};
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

async fn handle_socket(mut socket: WebSocket, state: AppState) {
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

    while let Some(msg) = socket.recv().await {
        match msg {
            Ok(Message::Binary(bytes)) => {
                if handle.send_pcm(bytes.to_vec()).is_err() {
                    error!(%session_id, "session closed, dropping audio chunk");
                    break;
                }
            }
            Ok(Message::Text(text)) => {
                info!(%session_id, %text, "received text frame (ignored)");
            }
            Ok(Message::Close(frame)) => {
                info!(%session_id, ?frame, "websocket close received");
                break;
            }
            Ok(Message::Ping(data)) => {
                if socket.send(Message::Pong(data)).await.is_err() {
                    break;
                }
            }
            Ok(Message::Pong(_)) => {}
            Err(e) => {
                error!(%session_id, error = %e, "websocket error");
                break;
            }
        }
    }

    handle.close();
    info!(%session_id, "websocket disconnected");
}

#[allow(dead_code)]
fn mk_close_frame(reason: &str) -> CloseFrame {
    CloseFrame {
        code: axum::extract::ws::close_code::NORMAL,
        reason: reason.to_owned().into(),
    }
}
