use axum::extract::Query;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::agent_profile::{fetch_profile, AgentProfile};
use crate::session::{SessionActor, SessionActorDeps, SessionEvent, bytes_to_samples};
use crate::state::AppState;

const MAX_FRAME_BYTES: usize = 2_097_152;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientMessage {
    Pause,
    Resume,
    SetAgentConfig {
        #[serde(default)]
        thinking_enabled: Option<bool>,
        #[serde(default)]
        reasoning_effort: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
pub struct AgentQuery {
    pub agent_id: Option<String>,
    pub session_id: String,
}

pub async fn websocket_handler(
    ws: WebSocketUpgrade,
    Query(query): Query<AgentQuery>,
    State(state): State<AppState>,
) -> Response {
    let session_id = match Uuid::parse_str(&query.session_id) {
        Ok(id) => id,
        Err(e) => {
            error!(error = %e, session_id = %query.session_id, "invalid session_id query param");
            return StatusCode::BAD_REQUEST.into_response();
        }
    };

    let profile = match query.agent_id {
        Some(ref id) => match fetch_profile(
            &state.http_client,
            &state.settings.upstream.url,
            Some(id.as_str()),
        )
        .await
        {
            Ok(Some(profile)) => Some(profile),
            Ok(None) => {
                return StatusCode::BAD_REQUEST.into_response();
            }
            Err(e) => {
                error!(agent_id = %id, error = %e, "failed to fetch agent profile");
                return StatusCode::BAD_REQUEST.into_response();
            }
        },
        None => None,
    };

    ws.on_upgrade(move |socket| handle_socket(socket, state, profile, session_id))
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
                    Ok(ClientMessage::SetAgentConfig {
                        thinking_enabled,
                        reasoning_effort,
                    }) => {
                        if events_tx
                            .send(SessionEvent::SetAgentConfig {
                                thinking_enabled,
                                reasoning_effort,
                            })
                            .await
                            .is_err()
                        {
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

async fn handle_socket(socket: WebSocket, state: AppState, agent_profile: Option<AgentProfile>, session_id: Uuid) {
    let span = tracing::info_span!(
        "ws_session",
        service = "audio-pipeline",
        %session_id,
    );
    let _enter = span.enter();
    info!(%session_id, agent_id = ?agent_profile.as_ref().map(|p| p.id.as_str()), "websocket connected");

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
            ai_memory: state.ai_memory.clone(),
            agent: state.agent.clone(),
            tts: state.tts.clone(),
            agent_profile,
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
