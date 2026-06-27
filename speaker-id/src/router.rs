use axum::{Router, routing::{get, post}};
use tower_http::LatencyUnit;
use tower_http::trace::{DefaultOnResponse, TraceLayer};

use crate::handler;
use crate::state::AppState;

pub fn new(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handler::health::health_check))
        .route("/embed", post(handler::identify::embed))
        .layer(
            TraceLayer::new_for_http()
                .on_response(DefaultOnResponse::new()
                .latency_unit(LatencyUnit::Nanos)),
        )
        .with_state(state)
}
