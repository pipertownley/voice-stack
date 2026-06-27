use axum::{Router, routing::{get, post, put, delete}};
use tower_http::LatencyUnit;
use tower_http::trace::{DefaultOnResponse, TraceLayer};

use crate::handler;
use crate::state::AppState;

pub fn new(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handler::health::health_check))
        .route("/stores", get(handler::store::list_stores))
        .route("/stores", post(handler::store::create_store))
        .route("/stores/{name}", delete(handler::store::drop_store))
        .route("/stores/{name}/items", post(handler::store::insert_item))
        .route("/stores/{name}/items", get(handler::store::query_items))
        .route("/stores/{name}/items/batch", post(handler::store::batch_insert_items))
        .route("/stores/{name}/items/{id}", get(handler::store::get_item))
        .route("/stores/{name}/items/{id}", put(handler::store::update_item))
        .route("/stores/{name}/search", post(handler::store::search_items))
        .route("/stores/{name}/items/{id}", delete(handler::store::delete_item))
        .layer(
            TraceLayer::new_for_http()
                .on_response(DefaultOnResponse::new()
                .latency_unit(LatencyUnit::Nanos)),
        )
        .with_state(state)
}
