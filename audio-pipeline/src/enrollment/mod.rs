pub mod user;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{error, info};
use uuid::Uuid;

use crate::state::AppState;
use crate::tts::TtsClient;
use crate::tts::resample::resample_i16;

#[derive(Debug, Deserialize)]
pub struct EnrollAgentRequest {
    pub text: String,
    pub label: String,
}

#[derive(Debug, Serialize)]
pub struct EnrollAgentResponse {
    pub speaker_id: uuid::Uuid,
}

pub async fn enroll_agent(
    State(state): State<AppState>,
    Json(req): Json<EnrollAgentRequest>,
) -> impl IntoResponse {
    info!(label = %req.label, "enrolling agent voice");

    let nil = Uuid::nil();
    let tts_client = TtsClient::new(state.http_client.clone(), state.settings.tts.clone());

    let pcm_24k = match tts_client.synthesize_to_buffer(&req.text, None, nil, nil).await {
        Ok(pcm) => pcm,
        Err(e) => {
            error!(error = %e, "tts synthesis failed");
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({"error": "tts synthesis failed"})),
            );
        }
    };

    let samples_24k: Vec<i16> = pcm_24k
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();

    let samples_16k = resample_i16(&samples_24k, 24000, 16000);

    let embedding = match state.speaker_id.embed(&samples_16k, nil, nil).await {
        Ok(emb) => emb,
        Err(e) => {
            error!(error = %e, "speaker-id embedding failed");
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({"error": "speaker-id embedding failed"})),
            );
        }
    };

    let speaker_id = match state
        .speaker_matcher
        .enroll_agent(&embedding, &req.label, nil, nil)
        .await
    {
        Ok(id) => id,
        Err(e) => {
            error!(error = %e, "speaker enrollment failed");
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({"error": "speaker enrollment failed"})),
            );
        }
    };

    info!(speaker_id = %speaker_id, label = %req.label, "agent voice enrolled");

    (StatusCode::OK, Json(json!({ "speaker_id": speaker_id })))
}
