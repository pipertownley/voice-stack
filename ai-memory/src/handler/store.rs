use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::HeaderMap;
use serde::Deserialize;
use uuid::Uuid;

use crate::error::AppResult;
use crate::state::AppState;

fn agent_id_from_headers(headers: &HeaderMap, scope: Option<&str>) -> Option<String> {
    if scope == Some("shared") {
        return None;
    }
    headers
        .get("X-Agent-Id")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .map(String::from)
}

#[derive(Deserialize)]
pub struct UpsertSpeakerRequest {
    pub name: String,
    pub role: String,
}

pub async fn upsert_speaker(
    State(state): State<AppState>,
    Json(req): Json<UpsertSpeakerRequest>,
) -> AppResult<Json<serde_json::Value>> {
    let id = state
        .storage
        .upsert_speaker(&req.name, &req.role)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(serde_json::json!({"speaker_id": id})))
}

#[derive(Deserialize)]
pub struct InsertEmbeddingRequest {
    pub embedding: Vec<f32>,
}

pub async fn insert_embedding(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<InsertEmbeddingRequest>,
) -> AppResult<Json<()>> {
    state
        .storage
        .insert_embedding(speaker_id, &req.embedding)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct SearchEmbeddingsRequest {
    pub embedding: Vec<f32>,
    #[serde(default = "default_limit")]
    pub limit: i64,
    #[serde(default)]
    pub max_distance: Option<f64>,
    #[serde(default)]
    pub role: Option<String>,
}

fn default_limit() -> i64 {
    10
}

pub async fn search_embeddings(
    State(state): State<AppState>,
    Json(req): Json<SearchEmbeddingsRequest>,
) -> AppResult<Json<Vec<crate::store::VoiceEmbeddingSearch>>> {
    let results = state
        .storage
        .search_embeddings(&req.embedding, req.limit, req.max_distance, req.role.as_deref())
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(results))
}

pub async fn create_user_speaker(
    State(state): State<AppState>,
) -> AppResult<Json<serde_json::Value>> {
    let id = state
        .storage
        .create_user_speaker()
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(serde_json::json!({"speaker_id": id})))
}

pub async fn get_speaker(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
) -> AppResult<Json<crate::store::SpeakerInfo>> {
    let speaker = state
        .storage
        .get_speaker(speaker_id)
        .await
        .map_err(crate::error::AppError::internal)?
        .ok_or_else(|| crate::error::AppError::NotFound(format!("speaker {speaker_id}")))?;
    Ok(Json(speaker))
}

#[derive(Deserialize)]
pub struct SetSpeakerNameRequest {
    pub name: String,
}

pub async fn set_speaker_name(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<SetSpeakerNameRequest>,
) -> AppResult<Json<serde_json::Value>> {
    match state.storage.set_speaker_name(speaker_id, &req.name).await {
        Ok(()) => Ok(Json(serde_json::json!({"speaker_id": speaker_id, "merged": false}))),
        Err(crate::store::StoreError::Database(sqlx::Error::Database(db_err)))
            if db_err.code().as_deref() == Some("23505") =>
        {
            let speaker = state
                .storage
                .get_speaker(speaker_id)
                .await
                .map_err(crate::error::AppError::internal)?
                .ok_or_else(|| {
                    crate::error::AppError::NotFound(format!("speaker {speaker_id}"))
                })?;

            let existing_id = state
                .storage
                .find_speaker_by_name(&req.name, &speaker.role)
                .await
                .map_err(crate::error::AppError::internal)?
                .ok_or_else(|| {
                    crate::error::AppError::Conflict(format!(
                        "speaker name '{}' is already in use but no existing speaker found",
                        req.name
                    ))
                })?;

            state
                .storage
                .merge_speakers(speaker_id, existing_id)
                .await
                .map_err(crate::error::AppError::internal)?;

            tracing::info!(
                source = %speaker_id,
                target = %existing_id,
                name = %req.name,
                "auto-merged speakers on name conflict"
            );

            Ok(Json(serde_json::json!({"speaker_id": existing_id, "merged": true})))
        }
        Err(e) => Err(crate::error::AppError::internal(e)),
    }
}

pub async fn merge_speakers(
    State(state): State<AppState>,
    Path((source_id, target_id)): Path<(Uuid, Uuid)>,
) -> AppResult<Json<()>> {
    state
        .storage
        .merge_speakers(source_id, target_id)
        .await
        .map_err(crate::error::AppError::internal)?;
    tracing::info!(source = %source_id, target = %target_id, "speakers merged via explicit merge endpoint");
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct UpsertMemoryRequest {
    pub key: String,
    pub content: serde_json::Value,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default = "default_scope")]
    pub scope: String,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

fn default_category() -> String {
    "general".into()
}

fn default_scope() -> String {
    "private".into()
}

pub async fn upsert_memory(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    headers: HeaderMap,
    Json(req): Json<UpsertMemoryRequest>,
) -> AppResult<Json<()>> {
    let agent_id = agent_id_from_headers(&headers, Some(&req.scope));
    state
        .storage
        .upsert_memory(
            speaker_id,
            &req.key,
            req.content,
            &req.category,
            req.embedding.as_deref(),
            agent_id,
        )
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

pub async fn get_memory(
    State(state): State<AppState>,
    Path((speaker_id, key)): Path<(Uuid, String)>,
    headers: HeaderMap,
) -> AppResult<Json<crate::store::SpeakerMemory>> {
    let agent_id = agent_id_from_headers(&headers, None);
    let memory = state
        .storage
        .get_memory(speaker_id, &key, agent_id)
        .await
        .map_err(crate::error::AppError::internal)?
        .ok_or_else(|| crate::error::AppError::NotFound(format!("memory {key}")))?;
    Ok(Json(memory))
}

#[derive(Deserialize)]
pub struct ListMemoriesQuery {
    #[serde(default)]
    pub category: Option<String>,
}

pub async fn list_memories(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    headers: HeaderMap,
    Query(params): Query<ListMemoriesQuery>,
) -> AppResult<Json<Vec<crate::store::SpeakerMemory>>> {
    let agent_id = agent_id_from_headers(&headers, None);
    let memories = if let Some(cat) = &params.category {
        state
            .storage
            .list_memories_by_category(speaker_id, cat, agent_id)
            .await
    } else {
        state.storage.list_memories(speaker_id, agent_id).await
    }
    .map_err(crate::error::AppError::internal)?;
    Ok(Json(memories))
}

#[derive(Deserialize)]
pub struct SearchMemoriesRequest {
    pub query_embedding: Vec<f32>,
    #[serde(default = "default_search_limit")]
    pub limit: i64,
}

fn default_search_limit() -> i64 {
    5
}

pub async fn search_memories(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    headers: HeaderMap,
    Json(req): Json<SearchMemoriesRequest>,
) -> AppResult<Json<Vec<crate::store::MemorySearchResult>>> {
    let agent_id = agent_id_from_headers(&headers, None);
    let results = state
        .storage
        .search_memories(speaker_id, &req.query_embedding, req.limit, agent_id)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(results))
}

#[derive(Deserialize)]
pub struct SaveConversationRequest {
    pub session_id: String,
    pub turns: Vec<crate::store::ConversationTurn>,
    #[serde(default)]
    pub embeddings: Option<Vec<Vec<f32>>>,
}

pub async fn save_conversation_turns(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<SaveConversationRequest>,
) -> AppResult<Json<()>> {
    state
        .storage
        .save_conversation_turns(
            speaker_id,
            &req.session_id,
            &req.turns,
            req.embeddings.as_deref(),
        )
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct LoadConversationQuery {
    #[serde(default = "default_conversation_limit")]
    pub limit: i64,
    #[serde(default)]
    pub after: Option<chrono::DateTime<chrono::Utc>>,
}

fn default_conversation_limit() -> i64 {
    100
}

pub async fn load_conversation_turns(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Query(params): Query<LoadConversationQuery>,
) -> AppResult<Json<Vec<crate::store::ConversationTurn>>> {
    let turns = if params.after.is_some() {
        state
            .storage
            .load_turns_after(speaker_id, params.after, params.limit)
            .await
    } else {
        state
            .storage
            .load_conversation_turns(speaker_id, params.limit)
            .await
    }
    .map_err(crate::error::AppError::internal)?;
    Ok(Json(turns))
}

#[derive(Deserialize)]
pub struct SearchTurnsRequest {
    pub query_embedding: Vec<f32>,
    #[serde(default = "default_turns_limit")]
    pub limit: i64,
}

fn default_turns_limit() -> i64 {
    10
}

pub async fn search_turns(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<SearchTurnsRequest>,
) -> AppResult<Json<Vec<crate::store::TurnSearchResult>>> {
    let results = state
        .storage
        .search_turns(speaker_id, &req.query_embedding, req.limit)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(results))
}

pub async fn get_summary(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
) -> AppResult<Json<Option<crate::store::SpeakerSummary>>> {
    let summary = state
        .storage
        .get_summary(speaker_id)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(summary))
}

#[derive(Deserialize)]
pub struct UpsertSummaryRequest {
    pub summary: String,
    #[serde(default)]
    pub dreamed_up_to: Option<chrono::DateTime<chrono::Utc>>,
}

pub async fn upsert_summary(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<UpsertSummaryRequest>,
) -> AppResult<Json<()>> {
    state
        .storage
        .upsert_summary(speaker_id, &req.summary, req.dreamed_up_to)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct PruneTurnsRequest {
    pub keep_count: i64,
}

pub async fn prune_old_turns(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<PruneTurnsRequest>,
) -> AppResult<Json<serde_json::Value>> {
    let pruned = state
        .storage
        .prune_old_turns(speaker_id, req.keep_count)
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(serde_json::json!({"pruned": pruned})))
}

pub async fn list_dreamable_speakers(
    State(state): State<AppState>,
) -> AppResult<Json<Vec<crate::store::DreamableSpeaker>>> {
    let speakers = state
        .storage
        .list_dreamable_speakers()
        .await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(speakers))
}
