use axum::{Router, routing::{get, post, put}};
use tower_http::LatencyUnit;
use tower_http::trace::{DefaultOnResponse, TraceLayer};

use crate::handler;
use crate::state::AppState;

pub fn new(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handler::health::health_check))
        .route("/speakers", post(handler::store::upsert_speaker))
        .route("/speakers/user", post(handler::store::create_user_speaker))
        .route("/speakers/{speaker_id}", get(handler::store::get_speaker))
        .route("/speakers/{speaker_id}/name", put(handler::store::set_speaker_name))
        .route("/speakers/{speaker_id}/embeddings", post(handler::store::insert_embedding))
        .route("/embeddings/search", post(handler::store::search_embeddings))
        .route("/speakers/{speaker_id}/facts", post(handler::store::upsert_speaker_fact))
        .route("/speakers/{speaker_id}/facts/{key}", get(handler::store::get_speaker_fact))
        .route("/speakers/{speaker_id}/facts", get(handler::store::list_speaker_facts))
        .route("/speakers/{speaker_id}/turns", post(handler::store::save_conversation_turns))
        .route("/speakers/{speaker_id}/turns", get(handler::store::load_conversation_turns))
        .layer(
            TraceLayer::new_for_http()
                .on_response(DefaultOnResponse::new()
                .latency_unit(LatencyUnit::Nanos)),
        )
        .with_state(state)
}
