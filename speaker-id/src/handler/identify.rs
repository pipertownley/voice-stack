use std::convert::TryInto;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use serde::Serialize;

use crate::error::AppResult;
use crate::state::AppState;

#[derive(Serialize)]
pub struct EmbedResponse {
    pub embedding: Vec<f32>,
}

const EXPECTED_CONTENT_TYPE: &str = "audio/L16;rate=16000";

pub async fn embed(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: axum::body::Body,
) -> AppResult<Json<EmbedResponse>> {
    let content_type = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !content_type.starts_with("audio/L16") {
        return Err(crate::error::AppError::BadRequest(
            format!("expected Content-Type: {EXPECTED_CONTENT_TYPE}"),
        ));
    }
    if !content_type.contains("rate=16000") {
        return Err(crate::error::AppError::BadRequest(
            "sample rate must be 16000 Hz".into(),
        ));
    }

    let bytes = axum::body::to_bytes(body, 1_000_000).await
        .map_err(|e| crate::error::AppError::BadRequest(format!("failed to read body: {e}")))?;

    let model = state.model.clone();
    let embedding = tokio::task::spawn_blocking(move || {
        let model = model.lock().map_err(|e| {
            anyhow::anyhow!("lock error: {e}")
        })?;
        model.embed(&bytes)
    })
    .await
    .map_err(|e| crate::error::AppError::Internal(e.into()))??;

    let vec: Vec<f32> = embedding.try_into().map_err(|e: tch::TchError| {
        crate::error::AppError::Internal(e.into())
    })?;
    Ok(Json(EmbedResponse { embedding: vec }))
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::Router;
    use tower::util::ServiceExt;
    use crate::router;
    use crate::state::AppState;
    use crate::model::SpeakerModel;

    fn setup_app() -> Router {
        let model = SpeakerModel::load_default().expect("Failed to load model");
        let state = AppState::new(crate::config::Settings::default(), model);
        router::new(state)
    }

    fn sine_pcm(freq: f32, duration_secs: f32, sample_rate: u32) -> Vec<u8> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        let mut pcm = Vec::with_capacity(num_samples * 2);
        for i in 0..num_samples {
            let t = i as f32 / sample_rate as f32;
            let sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.5;
            let clamped = (sample * 32767.0).clamp(-32768.0, 32767.0) as i16;
            pcm.extend_from_slice(&clamped.to_le_bytes());
        }
        pcm
    }

    #[tokio::test]
    async fn test_embed_endpoint() {
        let app = setup_app();
        let pcm = sine_pcm(440.0, 3.0, 16000);

        let res = app
            .clone()
            .oneshot(
                Request::post("/embed")
                    .header("content-type", "audio/L16;rate=16000")
                    .body(Body::from(pcm))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        let embedding = body["embedding"].as_array().unwrap();
        assert_eq!(embedding.len(), 128);
    }

    #[tokio::test]
    async fn test_embed_short_audio_pads_to_3s() {
        let app = setup_app();
        let pcm = sine_pcm(440.0, 1.0, 16000);

        let res = app
            .clone()
            .oneshot(
                Request::post("/embed")
                    .header("content-type", "audio/L16;rate=16000")
                    .body(Body::from(pcm))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_embed_rejects_missing_content_type() {
        let app = setup_app();
        let pcm = sine_pcm(440.0, 1.0, 16000);

        let res = app
            .clone()
            .oneshot(
                Request::post("/embed")
                    .body(Body::from(pcm))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_embed_rejects_wrong_sample_rate() {
        let app = setup_app();
        let pcm = sine_pcm(440.0, 1.0, 16000);

        let res = app
            .clone()
            .oneshot(
                Request::post("/embed")
                    .header("content-type", "audio/L16;rate=8000")
                    .body(Body::from(pcm))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }
}
