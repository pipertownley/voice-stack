use axum::{
    Router,
    extract::Request,
    middleware::{Next, from_fn},
    response::Response,
    routing::{get, post, put},
};
use tower_http::LatencyUnit;
use tower_http::trace::{DefaultOnResponse, TraceLayer};
use tracing::Instrument;

use crate::handler;
use crate::state::AppState;

pub fn new(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handler::health::health_check))
        .route("/speakers", post(handler::store::upsert_speaker))
        .route("/speakers/user", post(handler::store::create_user_speaker))
        .route("/speakers/{speaker_id}", get(handler::store::get_speaker))
        .route(
            "/speakers/{speaker_id}/name",
            put(handler::store::set_speaker_name),
        )
        .route(
            "/speakers/{source_id}/merge-into/{target_id}",
            post(handler::store::merge_speakers),
        )
        .route(
            "/speakers/{speaker_id}/embeddings",
            post(handler::store::insert_embedding),
        )
        .route(
            "/embeddings/search",
            post(handler::store::search_embeddings),
        )
        .route(
            "/speakers/{speaker_id}/memories",
            post(handler::store::upsert_memory),
        )
        .route(
            "/speakers/{speaker_id}/memories/{key}",
            get(handler::store::get_memory),
        )
        .route(
            "/speakers/{speaker_id}/memories",
            get(handler::store::list_memories),
        )
        .route(
            "/speakers/{speaker_id}/memories/search",
            post(handler::store::search_memories),
        )
        .route(
            "/speakers/{speaker_id}/turns/search",
            post(handler::store::search_turns),
        )
        .route(
            "/speakers/{speaker_id}/turns",
            post(handler::store::save_conversation_turns),
        )
        .route(
            "/speakers/{speaker_id}/turns",
            get(handler::store::load_conversation_turns),
        )
        .route(
            "/speakers/{speaker_id}/summary",
            get(handler::store::get_summary),
        )
        .route(
            "/speakers/{speaker_id}/summary",
            put(handler::store::upsert_summary),
        )
        .route(
            "/speakers/{speaker_id}/turns/prune",
            post(handler::store::prune_old_turns),
        )
        .route(
            "/speakers/dreamable",
            get(handler::store::list_dreamable_speakers),
        )
        .layer(from_fn(trace_middleware))
        .layer(
            TraceLayer::new_for_http()
                .on_response(DefaultOnResponse::new().latency_unit(LatencyUnit::Nanos)),
        )
        .with_state(state)
}

async fn trace_middleware(request: Request, next: Next) -> Response {
    let session_id = request
        .headers()
        .get("X-Session-ID")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let turn_id = request
        .headers()
        .get("X-Turn-ID")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let span = tracing::info_span!(
        "request",
        service = "ai-memory",
        session_id = %session_id,
        turn_id = %turn_id,
    );

    let start = std::time::Instant::now();
    let response = next.run(request).instrument(span).await;
    let duration_ms = start.elapsed().as_millis();

    tracing::info!(
        method = %method,
        path = %path,
        status = %response.status(),
        duration_ms,
        "request completed"
    );

    response
}
