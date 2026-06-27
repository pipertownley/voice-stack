use axum::Json;
use axum::extract::State;
use serde::Serialize;

use crate::error::AppResult;
use crate::state::AppState;

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: String,
}

pub async fn health_check(
    State(state): State<AppState>,
) -> AppResult<Json<HealthResponse>> {
    let db_status = state.storage.health_check().await
        .map_err(|e| crate::error::AppError::internal(e))?;
    Ok(Json(HealthResponse { status: db_status }))
}
