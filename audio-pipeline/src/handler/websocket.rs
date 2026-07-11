use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::session::{SessionActor, SessionActorDeps, SessionEvent, bytes_to_samples};
use crate::state::AppState;

const MAX_FRAME_BYTES: usize = 2_097_152;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientMessage {
    Pause,
    Resume,
}

pub async fn websocket_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn run_writer_task(
    mut ws_sender: futures::stream::SplitSink<WebSocket, Message>,
    mut rx: mpsc::Receiver<Message>,
) {
    while let Some(msg) = rx.recv().await {
        if ws_sender.send(msg).await.is_err() {
            break;
        }
    }
}

async fn run_reader_loop(
    mut ws_receiver: futures::stream::SplitStream<WebSocket>,
    events_tx: mpsc::Sender<SessionEvent>,
    ws_out_tx: mpsc::Sender<Message>,
    session_id: Uuid,
) {
    loop {
        match ws_receiver.next().await {
            Some(Ok(Message::Binary(bytes))) => {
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
                if events_tx.send(SessionEvent::Audio(samples)).await.is_err() {
                    break;
                }
            }
            Some(Ok(Message::Text(text))) => {
                match serde_json::from_str::<ClientMessage>(text.as_str()) {
                    Ok(ClientMessage::Pause) => {
                        if events_tx.send(SessionEvent::Pause).await.is_err() {
                            break;
                        }
                    }
                    Ok(ClientMessage::Resume) => {
                        if events_tx.send(SessionEvent::Resume).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        warn!(%session_id, error = %e, text = %text, "unknown client message");
                    }
                }
            }
            Some(Ok(Message::Close(_))) => {
                info!(%session_id, "websocket close");
                let _ = events_tx.send(SessionEvent::Close).await;
                break;
            }
            Some(Ok(Message::Ping(data))) => {
                let _ = ws_out_tx.send(Message::Pong(data)).await;
            }
            Some(Err(e)) => {
                error!(%session_id, error = %e, "websocket error");
                let _ = events_tx.send(SessionEvent::Close).await;
                break;
            }
            None => {
                let _ = events_tx.send(SessionEvent::Close).await;
                break;
            }
            _ => {}
        }
    }
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let session_id = Uuid::new_v4();
    info!(%session_id, "websocket connected");

    let (ws_sender, ws_receiver) = socket.split();
    let (ws_out_tx, ws_out_rx) = mpsc::channel(crate::session::AUDIO_OUT_CAPACITY);

    let writer_handle = tokio::spawn(run_writer_task(ws_sender, ws_out_rx));

    let (events_tx, session_handle) = SessionActor::spawn(
        session_id,
        ws_out_tx.clone(),
        SessionActorDeps {
            settings: state.settings.clone(),
            vad: state.vad.clone(),
            asr: state.asr.clone(),
            speaker_id: state.speaker_id_actor.clone(),
            agent: state.agent.clone(),
            tts: state.tts.clone(),
        },
    );

    run_reader_loop(ws_receiver, events_tx.clone(), ws_out_tx.clone(), session_id).await;

    let _ = events_tx.send(SessionEvent::Close).await;
    drop(events_tx);
    drop(ws_out_tx);

    let _ = session_handle.await;
    let _ = writer_handle.await;
    info!(%session_id, "websocket disconnected");
}
