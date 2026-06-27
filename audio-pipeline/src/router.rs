use axum::routing::{get, post};
use axum::Router;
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
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health() -> &'static str {
    "ok"
}
