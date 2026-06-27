use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use serde::Serialize;
use tracing::info;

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

    let embedding = match state.speaker_id.embed(&samples).await {
        Ok(emb) => emb,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({"error": e.to_string()})),
            );
        }
    };

    let speaker_id = match state.speaker_matcher.enroll_user(&embedding, label).await {
        Ok(id) => id,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": e.to_string()})),
            );
        }
    };

    info!(speaker_id = %speaker_id, label, "user enrolled from PCM");

    (
        StatusCode::OK,
        Json(serde_json::to_value(EnrollUserResponse { speaker_id }).unwrap()),
    )
}
