use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use tower_http::trace::TraceLayer;

use crate::enrollment::{enroll_agent, user::enroll_user};
use crate::handler::websocket::websocket_handler;
use crate::state::AppState;

pub fn new(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ws", get(websocket_handler))
        .route("/enroll/agent", post(enroll_agent))
        .route("/enroll/user", post(enroll_user))
        .route("/speakers/set-label", post(set_speaker_label))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "whisper_url": state.settings.whisper.url,
        "speaker_id_url": state.settings.speaker_id.url,
    }))
}

#[derive(Debug, Deserialize)]
struct SetLabelRequest {
    speaker_id: uuid::Uuid,
    label: String,
}

async fn set_speaker_label(
    State(state): State<AppState>,
    Json(req): Json<SetLabelRequest>,
) -> impl IntoResponse {
    let nil = uuid::Uuid::nil();
    match state
        .speaker_matcher
        .set_label(req.speaker_id, &req.label, nil, nil)
        .await
    {
        Ok(canonical_id) => {
            let merged = canonical_id != req.speaker_id;
            if merged {
                tracing::info!(
                    source = %req.speaker_id,
                    canonical = %canonical_id,
                    "speaker merged during set_label"
                );
            }
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "ok": true,
                    "speaker_id": canonical_id,
                    "merged": merged,
                })),
            )
        }
        Err(e) => {
            tracing::error!(error = %e, "set speaker label failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "set speaker label failed"})),
            )
        }
    }
}
