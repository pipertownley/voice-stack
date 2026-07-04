use std::collections::HashMap;

use axum::extract::{Path, Query, State};
use axum::Json;
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::agent::AgentId;
use crate::error::AppResult;
use crate::state::AppState;
use crate::store::{SearchResult, StoreConfig, StoreRecord, StoreError};

#[derive(Serialize)]
pub struct StoreListResponse {
    pub stores: Vec<String>,
}

pub async fn list_stores(
    agent: AgentId,
    State(state): State<AppState>,
) -> AppResult<Json<StoreListResponse>> {
    let stores = state.storage.list_stores(&agent.0).await
        .map_err(|e| crate::error::AppError::internal(e))?;
    Ok(Json(StoreListResponse { stores }))
}

#[derive(Deserialize)]
pub struct CreateStoreRequest {
    pub name: String,
    #[serde(default)]
    pub embedding_dimensions: Option<u32>,
    #[serde(default)]
    pub indexed_fields: Vec<String>,
}

#[derive(Serialize)]
pub struct CreateStoreResponse {
    pub name: String,
}

pub async fn create_store(
    agent: AgentId,
    State(state): State<AppState>,
    Json(req): Json<CreateStoreRequest>,
) -> AppResult<Json<CreateStoreResponse>> {
    if req.name.trim().is_empty() {
        return Err(crate::error::AppError::Conflict("store name cannot be empty".into()));
    }
    let config = StoreConfig {
        embedding_dimensions: req.embedding_dimensions.filter(|&d| d > 0),
        indexed_fields: req.indexed_fields,
    };
    state.storage.create_store(&agent.0, &req.name, config).await
        .map_err(|e| match e {
            StoreError::AlreadyExists(name) => crate::error::AppError::Conflict(name),
            other => crate::error::AppError::internal(other),
        })?;
    Ok(Json(CreateStoreResponse { name: req.name }))
}

pub async fn drop_store(
    agent: AgentId,
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> AppResult<Json<()>> {
    state.storage.drop_store(&agent.0, &name).await
        .map_err(|e| crate::error::AppError::internal(e))?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct InsertItemRequest {
    pub data: serde_json::Value,
    #[serde(default)]
    pub embedding: Option<Vector>,
}

pub async fn insert_item(
    agent: AgentId,
    State(state): State<AppState>,
    Path(store_name): Path<String>,
    Json(req): Json<InsertItemRequest>,
) -> AppResult<Json<StoreRecord>> {
    let record = state.storage.insert_item(&agent.0, &store_name, req.data, req.embedding).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            StoreError::EmbeddingsNotEnabled(name) => crate::error::AppError::Conflict(name),
            other => crate::error::AppError::internal(other),
        })?;
    Ok(Json(record))
}

pub async fn query_items(
    agent: AgentId,
    State(state): State<AppState>,
    Path(store_name): Path<String>,
    Query(params): Query<HashMap<String, String>>,
) -> AppResult<Json<Vec<StoreRecord>>> {
    let filters: Vec<(&str, &str)> = params.iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let items = state.storage.query_items(&agent.0, &store_name, &filters).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            other => crate::error::AppError::internal(other),
        })?;
    Ok(Json(items))
}

#[derive(Deserialize)]
pub struct BatchInsertItem {
    pub data: serde_json::Value,
    #[serde(default)]
    pub embedding: Option<Vector>,
}

#[derive(Deserialize)]
pub struct BatchInsertRequest {
    pub items: Vec<BatchInsertItem>,
}

pub async fn batch_insert_items(
    agent: AgentId,
    State(state): State<AppState>,
    Path(store_name): Path<String>,
    Json(req): Json<BatchInsertRequest>,
) -> AppResult<Json<Vec<StoreRecord>>> {
    let pairs: Vec<_> = req.items.into_iter()
        .map(|item| (item.data, item.embedding))
        .collect();
    let records = state.storage.batch_insert_items(&agent.0, &store_name, pairs).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            StoreError::EmbeddingsNotEnabled(name) => crate::error::AppError::Conflict(name),
            other => crate::error::AppError::internal(other),
        })?;
    Ok(Json(records))
}

pub async fn get_item(
    agent: AgentId,
    State(state): State<AppState>,
    Path((store_name, item_id)): Path<(String, Uuid)>,
) -> AppResult<Json<StoreRecord>> {
    let record = state.storage.get_item(&agent.0, &store_name, item_id).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            other => crate::error::AppError::internal(other),
        })?
        .ok_or_else(|| crate::error::AppError::NotFound(format!("item {item_id}")))?;
    Ok(Json(record))
}

#[derive(Deserialize)]
pub struct UpdateItemRequest {
    pub data: serde_json::Value,
    #[serde(default)]
    pub embedding: Option<Vector>,
}

pub async fn update_item(
    agent: AgentId,
    State(state): State<AppState>,
    Path((store_name, item_id)): Path<(String, Uuid)>,
    Json(req): Json<UpdateItemRequest>,
) -> AppResult<Json<StoreRecord>> {
    let record = state.storage.update_item(&agent.0, &store_name, item_id, req.data, req.embedding).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            other => crate::error::AppError::internal(other),
        })?
        .ok_or_else(|| crate::error::AppError::NotFound(format!("item {item_id}")))?;
    Ok(Json(record))
}

pub async fn delete_item(
    agent: AgentId,
    State(state): State<AppState>,
    Path((store_name, item_id)): Path<(String, Uuid)>,
) -> AppResult<Json<()>> {
    state.storage.delete_item(&agent.0, &store_name, item_id).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            other => crate::error::AppError::internal(other),
        })?;
    Ok(Json(()))
}

#[derive(Deserialize)]
pub struct SearchRequest {
    pub embedding: Vector,
    #[serde(default = "default_limit")]
    pub limit: i64,
    #[serde(default)]
    pub max_distance: Option<f64>,
}

fn default_limit() -> i64 { 10 }

pub async fn search_items(
    agent: AgentId,
    State(state): State<AppState>,
    Path(store_name): Path<String>,
    Json(req): Json<SearchRequest>,
) -> AppResult<Json<Vec<SearchResult>>> {
    let results = state.storage.search_items(&agent.0, &store_name, &req.embedding, req.limit, req.max_distance).await
        .map_err(|e| match e {
            StoreError::NotFound(name) => crate::error::AppError::NotFound(name),
            StoreError::EmbeddingsNotEnabled(name) => crate::error::AppError::Conflict(name),
            other => crate::error::AppError::internal(other),
        })?;
    Ok(Json(results))
}

#[cfg(test)]
mod tests {
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use serde_json::json;
    use std::sync::Arc;
    use tower::util::ServiceExt;
    use testcontainers::runners::AsyncRunner;
    use testcontainers::core::ContainerPort;
    use testcontainers::ImageExt;
    use crate::router;
    use crate::state::AppState;
    use crate::store::{PostgresStorage, StorageBackend};

    const TEST_AGENT: &str = "test_agent";

    async fn setup_app() -> (Router, testcontainers::ContainerAsync<testcontainers::GenericImage>) {
        let container = testcontainers::GenericImage::new("pgvector/pgvector", "pg17")
            .with_exposed_port(ContainerPort::Tcp(5432))
            .with_env_var("POSTGRES_USER", "postgres")
            .with_env_var("POSTGRES_PASSWORD", "postgres")
            .with_env_var("POSTGRES_DB", "test")
            .start()
            .await
            .expect("Failed to start postgres");

        let port = container.get_host_port_ipv4(5432).await.expect("Failed to get port");
        let url = format!("postgres://postgres:postgres@127.0.0.1:{port}/test");

        let pool = connect_with_retry(&url, 10).await;
        let storage = PostgresStorage::new(pool);
        storage.initialize().await.expect("init failed");

        let state = AppState::new(
            Default::default(),
            Arc::new(storage),
        );

        (router::new(state), container)
    }

    async fn connect_with_retry(url: &str, max_retries: u32) -> sqlx::PgPool {
        for attempt in 1..=max_retries {
            match sqlx::PgPool::connect(url).await {
                Ok(pool) => return pool,
                Err(e) => {
                    if attempt < max_retries {
                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    } else {
                        panic!("Failed to connect after {max_retries} attempts: {e}");
                    }
                }
            }
        }
        unreachable!()
    }

    #[tokio::test]
    async fn test_create_and_list_stores_api() {
        let (app, _container) = setup_app().await;

        let create = app
            .clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "my_store"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create.status(), StatusCode::OK);

        let list = app
            .clone()
            .oneshot(
                Request::get("/stores")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::empty()).unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(list.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(body["stores"], json!(["my_store"]));
    }

    #[tokio::test]
    async fn test_insert_and_query_items_api() {
        let (app, _container) = setup_app().await;

        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "notes"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let insert = app
            .clone()
            .oneshot(
                Request::post("/stores/notes/items")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"data": {"text": "hello"}})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(insert.status(), StatusCode::OK);

        let list = app
            .clone()
            .oneshot(
                Request::get("/stores/notes/items")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(list.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(body[0]["data"]["text"], "hello");
    }

    #[tokio::test]
    async fn test_create_duplicate_store_returns_conflict() {
        let (app, _container) = setup_app().await;

        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "dup"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let dup = app
            .clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "dup"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dup.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn test_insert_into_nonexistent_store_returns_not_found() {
        let (app, _container) = setup_app().await;

        let res = app
            .clone()
            .oneshot(
                Request::post("/stores/nonexistent/items")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"data": {}})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_crud_item_lifecycle() {
        let (app, _container) = setup_app().await;

        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "tasks"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let insert = app
            .clone()
            .oneshot(
                Request::post("/stores/tasks/items")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"data": {"status": "pending"}})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(insert.status(), StatusCode::OK);
        let inserted: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(insert.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        let item_id = inserted["id"].as_str().unwrap().to_string();

        let get = app
            .clone()
            .oneshot(
                Request::get(format!("/stores/tasks/items/{item_id}"))
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get.status(), StatusCode::OK);

        let update = app
            .clone()
            .oneshot(
                Request::put(format!("/stores/tasks/items/{item_id}"))
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"data": {"status": "done"}})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(update.status(), StatusCode::OK);
        let updated: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(update.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(updated["data"]["status"], "done");

        let delete = app
            .clone()
            .oneshot(
                Request::delete(format!("/stores/tasks/items/{item_id}"))
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(delete.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_missing_agent_header_returns_unauthorized() {
        let (app, _container) = setup_app().await;

        let res = app
            .clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&json!({"name": "x"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_batch_insert_api() {
        let (app, _container) = setup_app().await;

        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "batch_store"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let res = app
            .clone()
            .oneshot(
                Request::post("/stores/batch_store/items/batch")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({
                        "items": [
                            {"data": {"seq": 1}},
                            {"data": {"seq": 2}},
                            {"data": {"seq": 3}},
                        ],
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(body.as_array().unwrap().len(), 3);

        let list = app
            .clone()
            .oneshot(
                Request::get("/stores/batch_store/items")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let items: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(list.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(items.as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn test_vector_search_api() {
        let (app, _container) = setup_app().await;

        // Create store with 3-dimensional embeddings
        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "vectors", "embedding_dimensions": 3})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        // Insert items with embeddings
        for (emb, text) in [
            (vec![1.0, 0.0, 0.0], "x-axis"),
            (vec![0.0, 1.0, 0.0], "y-axis"),
            (vec![0.0, 0.0, 1.0], "z-axis"),
        ] {
            app.clone()
                .oneshot(
                    Request::post("/stores/vectors/items")
                        .header("content-type", "application/json")
                        .header("x-agent-id", TEST_AGENT)
                        .body(Body::from(serde_json::to_vec(&json!({
                            "data": {"text": text},
                            "embedding": emb,
                        })).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
        }

        // Search near x-axis
        let search = app
            .clone()
            .oneshot(
                Request::post("/stores/vectors/search")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({
                        "embedding": [0.9, 0.1, 0.0],
                        "limit": 3,
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(search.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(search.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(body[0]["data"]["text"], "x-axis");
        assert!(body[0]["distance"].as_f64().unwrap() < body[1]["distance"].as_f64().unwrap());
    }

    #[tokio::test]
    async fn test_search_on_non_vector_store_returns_conflict() {
        let (app, _container) = setup_app().await;

        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "plain"})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        let res = app
            .clone()
            .oneshot(
                Request::post("/stores/plain/search")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({
                        "embedding": [1.0, 2.0, 3.0],
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn test_search_with_max_distance_api() {
        let (app, _container) = setup_app().await;

        app.clone()
            .oneshot(
                Request::post("/stores")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({"name": "filtered", "embedding_dimensions": 3})).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        for (emb, text) in [
            (vec![1.0, 0.0, 0.0], "close"),
            (vec![1.0, 0.1, 0.0], "near"),
            (vec![-1.0, 0.0, 0.0], "far"),
        ] {
            app.clone()
                .oneshot(
                    Request::post("/stores/filtered/items")
                        .header("content-type", "application/json")
                        .header("x-agent-id", TEST_AGENT)
                        .body(Body::from(serde_json::to_vec(&json!({
                            "data": {"text": text},
                            "embedding": emb,
                        })).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
        }

        let res = app
            .clone()
            .oneshot(
                Request::post("/stores/filtered/search")
                    .header("content-type", "application/json")
                    .header("x-agent-id", TEST_AGENT)
                    .body(Body::from(serde_json::to_vec(&json!({
                        "embedding": [1.0, 0.0, 0.0],
                        "max_distance": 0.5,
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap(),
        )
        .unwrap();
        assert_eq!(body.as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn test_health_check() {
        let (app, _container) = setup_app().await;

        let res = app
            .clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }
}
