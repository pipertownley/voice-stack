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

/// Label a speaker in the voice-identity service, then bring the memory side
/// along: if the label collided and merged, reassign the source speaker's
/// memories to the canonical id, and record the name as a `user_name` fact.
async fn set_speaker_label(
    State(state): State<AppState>,
    Json(req): Json<SetLabelRequest>,
) -> impl IntoResponse {
    let outcome = match state.voice_identity.set_label(req.speaker_id, &req.label).await {
        Ok(outcome) => outcome,
        Err(e) => {
            tracing::error!(error = %e, "set speaker label failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "set speaker label failed"})),
            );
        }
    };

    if outcome.merged {
        tracing::info!(
            source = ?outcome.merged_from,
            canonical = %outcome.canonical_id,
            "speaker merged during set_label"
        );
    }

    // Dev mode mocks the whole voice/memory backend; skip real memory calls.
    if !state.settings.dev.use_mocks {
        let nil = uuid::Uuid::nil();
        if let Some(source) = outcome.merged_from {
            if let Err(e) = state
                .ai_memory
                .merge_speakers(source, outcome.canonical_id, nil, nil)
                .await
            {
                // The voice merge already happened; retrying the whole
                // set-label flow is safe (re-label is a no-op, merging an
                // already-merged speaker moves zero rows).
                tracing::error!(
                    error = %e,
                    source = %source,
                    canonical = %outcome.canonical_id,
                    "voice pools merged but memory merge failed; retry set-label"
                );
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "error": "memory merge failed",
                        "speaker_id": outcome.canonical_id,
                    })),
                );
            }
        }

        if let Err(e) = state
            .ai_memory
            .upsert_memory(
                outcome.canonical_id,
                "user_name",
                serde_json::Value::String(req.label.clone()),
                "identity",
                nil,
                nil,
            )
            .await
        {
            tracing::error!(error = %e, "storing user_name fact failed; retry set-label");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "error": "storing user_name fact failed",
                    "speaker_id": outcome.canonical_id,
                })),
            );
        }
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "ok": true,
            "speaker_id": outcome.canonical_id,
            "merged": outcome.merged,
        })),
    )
}
