use axum::routing::{get, post};
use axum::Router;
use tower_http::trace::TraceLayer;

use crate::enrollment::enroll_agent;
use crate::handler::websocket::websocket_handler;
use crate::state::AppState;

pub fn new(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ws", get(websocket_handler))
        .route("/enroll/agent", post(enroll_agent))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health() -> &'static str {
    "ok"
}
