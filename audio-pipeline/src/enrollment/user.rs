use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use serde::Serialize;
use serde_json::json;
use tracing::info;
use uuid::Uuid;

use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct EnrollUserResponse {
    pub speaker_id: uuid::Uuid,
}

pub async fn enroll_user(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    let label = headers
        .get("x-speaker-label")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("user");

    if body.len() % 2 != 0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "PCM data length must be even"})),
        );
    }

    let samples: Vec<i16> = body
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();

    let nil = Uuid::nil();
    let embedding = match state.speaker_id.embed(&samples, nil, nil).await {
        Ok(emb) => emb,
        Err(e) => {
            tracing::error!(error = %e, "speaker-id embedding failed during enrollment");
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({"error": "speaker-id embedding failed"})),
            );
        }
    };

    let speaker_id = match state.speaker_matcher.enroll_user(&embedding, label, nil, nil).await {
        Ok(id) => id,
        Err(e) => {
            tracing::error!(error = %e, "speaker enrollment failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "speaker enrollment failed"})),
            );
        }
    };

    info!(speaker_id = %speaker_id, label, "user enrolled from PCM");

    (StatusCode::OK, Json(json!({ "speaker_id": speaker_id })))
}
