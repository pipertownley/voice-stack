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
/// memories to the canonical id. The name itself is not written here — it rides
/// on every turn as the speaker label, and memory derives it from there.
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
        let memory_result = if let Some(source) = outcome.merged_from {
            // Collision: the voice pools merged, so the source speaker's memories
            // must follow to the canonical id (which memory then confirms and
            // extracts).
            state
                .memory
                .merge_speakers(source, outcome.canonical_id, nil, nil)
                .await
        } else {
            // Plain naming: no merge, but the speaker just became permanent.
            // Confirm them so memory forms the facts that piled up while they
            // were provisional.
            state.memory.confirm(outcome.canonical_id, nil, nil).await
        };

        if let Err(e) = memory_result {
            // The voice change already happened; retrying the whole set-label
            // flow is safe (re-label is a no-op, merging an already-merged
            // speaker moves zero rows, confirm is idempotent).
            tracing::error!(
                error = %e,
                canonical = %outcome.canonical_id,
                merged = outcome.merged,
                "voice identity updated but memory follow-through failed; retry set-label"
            );
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "error": "memory follow-through failed",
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
