use axum::extract::State;
use axum::Json;
use serde::Serialize;

use crate::error::AppResult;
use crate::state::AppState;

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub model_path: String,
}

pub async fn health_check(State(state): State<AppState>) -> AppResult<Json<HealthResponse>> {
    let model_ok = match state.model.try_lock() {
        Ok(_) => true,
        Err(std::sync::TryLockError::Poisoned(_)) => false,
        Err(std::sync::TryLockError::WouldBlock) => true,
    };
    let status = if model_ok { "ok" } else { "degraded" };
    Ok(Json(HealthResponse {
        status: status.to_string(),
        model_path: state.settings.model.path.clone(),
    }))
}
