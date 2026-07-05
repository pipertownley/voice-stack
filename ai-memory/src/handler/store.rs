use axum::extract::{Path, Query, State};
use axum::Json;
use serde::Deserialize;
use uuid::Uuid;

use crate::error::AppResult;
use crate::state::AppState;

#[derive(Deserialize)]
pub struct UpsertSpeakerRequest {
    pub name: String,
    pub role: String,
}

pub async fn upsert_speaker(
    State(state): State<AppState>,
    Json(req): Json<UpsertSpeakerRequest>,
) -> AppResult<Json<serde_json::Value>> {
    let id = state.storage.upsert_speaker(&req.name, &req.role).await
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
    state.storage.insert_embedding(speaker_id, &req.embedding).await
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
}

fn default_limit() -> i64 { 10 }

pub async fn search_embeddings(
    State(state): State<AppState>,
    Json(req): Json<SearchEmbeddingsRequest>,
) -> AppResult<Json<Vec<crate::store::VoiceEmbeddingSearch>>> {
    let results = state.storage.search_embeddings(&req.embedding, req.limit, req.max_distance).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(results))
}

pub async fn create_user_speaker(
    State(state): State<AppState>,
) -> AppResult<Json<serde_json::Value>> {
    let id = state.storage.create_user_speaker().await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(serde_json::json!({"speaker_id": id})))
}

pub async fn get_speaker(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
) -> AppResult<Json<crate::store::SpeakerInfo>> {
    let speaker = state.storage.get_speaker(speaker_id).await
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
) -> AppResult<Json<()>> {
    state.storage.set_speaker_name(speaker_id, &req.name).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct UpsertFactRequest {
    pub key: String,
    pub value: String,
}

pub async fn upsert_speaker_fact(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<UpsertFactRequest>,
) -> AppResult<Json<()>> {
    state.storage.upsert_fact(speaker_id, &req.key, &req.value).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

pub async fn get_speaker_fact(
    State(state): State<AppState>,
    Path((speaker_id, key)): Path<(Uuid, String)>,
) -> AppResult<Json<serde_json::Value>> {
    let value = state.storage.get_fact(speaker_id, &key).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(serde_json::json!({"value": value})))
}

pub async fn list_speaker_facts(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
) -> AppResult<Json<Vec<crate::store::SpeakerFact>>> {
    let facts = state.storage.list_facts(speaker_id).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(facts))
}

#[derive(Deserialize)]
pub struct SaveConversationRequest {
    pub session_id: String,
    pub turns: Vec<crate::store::ConversationTurn>,
}

pub async fn save_conversation_turns(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Json(req): Json<SaveConversationRequest>,
) -> AppResult<Json<()>> {
    state.storage.save_conversation_turns(speaker_id, &req.session_id, &req.turns).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct LoadConversationQuery {
    #[serde(default = "default_conversation_limit")]
    pub limit: i64,
}

fn default_conversation_limit() -> i64 { 100 }

pub async fn load_conversation_turns(
    State(state): State<AppState>,
    Path(speaker_id): Path<Uuid>,
    Query(params): Query<LoadConversationQuery>,
) -> AppResult<Json<Vec<crate::store::ConversationTurn>>> {
    let turns = state.storage.load_conversation_turns(speaker_id, params.limit).await
        .map_err(crate::error::AppError::internal)?;
    Ok(Json(turns))
}
