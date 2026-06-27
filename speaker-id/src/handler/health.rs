use axum::Json;
use serde::Serialize;

use crate::error::AppResult;

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
}

pub async fn health_check() -> AppResult<Json<HealthResponse>> {
    Ok(Json(HealthResponse { status: "ok" }))
}
