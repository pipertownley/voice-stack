use std::sync::Arc;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::AiMemoryConfig;
use axum::extract::Path;
use axum::routing::{post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tokio::net::TcpListener;

type EmbeddingRecord = (uuid::Uuid, Vec<f32>);
type MemoryRecord = (uuid::Uuid, String, serde_json::Value, String);

#[derive(Deserialize)]
struct EmbeddingBody {
    embedding: Vec<f32>,
}

struct MockAiMemory {
    search_results: Vec<serde_json::Value>,
    created_speaker_id: uuid::Uuid,
    speaker_name_set: Arc<tokio::sync::Mutex<Option<(uuid::Uuid, String)>>>,
    embedding_inserted: Arc<tokio::sync::Mutex<Vec<EmbeddingRecord>>>,
    memory_upserted: Arc<tokio::sync::Mutex<Vec<MemoryRecord>>>,
}

async fn spawn_mock_server(mock: MockAiMemory) -> (u16, tokio::task::JoinHandle<()>) {
    let search = Arc::new(tokio::sync::Mutex::new(mock.search_results));
    let speaker_id = mock.created_speaker_id;
    let name_set = mock.speaker_name_set;
    let emb_inserted = mock.embedding_inserted;
    let mem_upserted = mock.memory_upserted;

    let app = Router::new()
        .route(
            "/embeddings/search",
            post({
                let search = search.clone();
                move |Json(_body): Json<serde_json::Value>| {
                    let search = search.clone();
                    async move {
                        let results = search.lock().await.clone();
                        Json(results)
                    }
                }
            }),
        )
        .route(
            "/speakers/user",
            post({
                let id = speaker_id;
                move || async move { Json(json!({"speaker_id": id})) }
            }),
        )
        .route(
            "/speakers",
            post({
                let id = speaker_id;
                move |Json(_body): Json<serde_json::Value>| async move {
                    Json(json!({"speaker_id": id}))
                }
            }),
        )
        .route(
            "/speakers/{speaker_id}/embeddings",
            post({
                let emb = emb_inserted.clone();
                move |Path(speaker_id): Path<uuid::Uuid>, Json(body): Json<EmbeddingBody>| {
                    let emb = emb.clone();
                    async move {
                        emb.lock().await.push((speaker_id, body.embedding));
                        Json(json!({"ok": true}))
                    }
                }
            }),
        )
        .route(
            "/speakers/{speaker_id}/name",
            put({
                let ns = name_set.clone();
                move |Path(speaker_id): Path<uuid::Uuid>, Json(body): Json<serde_json::Value>| {
                    let ns = ns.clone();
                    async move {
                        let name = body["name"].as_str().expect("name field present").to_string();
                        *ns.lock().await = Some((speaker_id, name));
                        Json(json!({"speaker_id": speaker_id, "merged": false}))
                    }
                }
            }),
        )
        .route(
            "/speakers/{speaker_id}/memories",
            post({
                let mem = mem_upserted.clone();
                move |Path(speaker_id): Path<uuid::Uuid>, Json(body): Json<serde_json::Value>| {
                    let mem = mem.clone();
                    async move {
                        let key = body["key"].as_str().expect("key field present").to_string();
                        let content = body["content"].clone();
                        let category = body["category"].as_str().unwrap_or("general").to_string();
                        mem.lock().await.push((speaker_id, key, content, category));
                        Json(json!({"ok": true}))
                    }
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind listener");
    let port = listener.local_addr().expect("get local addr").port();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("server should run");
    });
    (port, handle)
}

fn client(port: u16) -> AiMemoryClient {
    AiMemoryClient::new(
        reqwest::Client::new(),
        AiMemoryConfig {
            url: format!("http://127.0.0.1:{port}"),
            agent_id: "test-agent".into(),
            timeout_ms: 5000,
        },
    )
}

#[tokio::test]
async fn test_identify_speaker_returns_match() {
    let match_id = uuid::Uuid::new_v4();
    let mock = MockAiMemory {
        search_results: vec![json!({
            "speaker_id": match_id,
            "speaker_name": "Alice",
            "speaker_role": "user",
            "distance": 0.12
        })],
        created_speaker_id: uuid::Uuid::nil(),
        speaker_name_set: Arc::new(tokio::sync::Mutex::new(None)),
        embedding_inserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
        memory_upserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    let result = client
        .identify_speaker(&vec![0.1; 256], Some(0.5), uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("identify_speaker should succeed")
        .expect("should have a match");
    assert_eq!(result.speaker_id, match_id);
    assert_eq!(result.speaker_name.as_deref(), Some("Alice"));
    assert_eq!(result.speaker_role, "user");
}

#[tokio::test]
async fn test_identify_speaker_no_match_returns_none() {
    let mock = MockAiMemory {
        search_results: vec![],
        created_speaker_id: uuid::Uuid::nil(),
        speaker_name_set: Arc::new(tokio::sync::Mutex::new(None)),
        embedding_inserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
        memory_upserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    let result = client
        .identify_speaker(&vec![0.1; 256], None, uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("identify_speaker should succeed");
    assert!(result.is_none());
}

#[tokio::test]
async fn test_create_user_speaker() {
    let new_id = uuid::Uuid::new_v4();
    let emb_inserted = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let mock = MockAiMemory {
        search_results: vec![],
        created_speaker_id: new_id,
        speaker_name_set: Arc::new(tokio::sync::Mutex::new(None)),
        embedding_inserted: emb_inserted.clone(),
        memory_upserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    let embedding = vec![0.5; 256];
    let speaker_id = client
        .create_user_speaker(&embedding, uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("create_user_speaker should succeed");
    assert_eq!(speaker_id, new_id);

    let inserted = emb_inserted.lock().await;
    assert_eq!(inserted.len(), 1);
    assert_eq!(inserted[0].0, new_id);
    assert_eq!(inserted[0].1, embedding);
}

#[tokio::test]
async fn test_insert_embedding() {
    let speaker_id = uuid::Uuid::new_v4();
    let emb_inserted = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let mock = MockAiMemory {
        search_results: vec![],
        created_speaker_id: uuid::Uuid::nil(),
        speaker_name_set: Arc::new(tokio::sync::Mutex::new(None)),
        embedding_inserted: emb_inserted.clone(),
        memory_upserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    let embedding = vec![0.3; 256];
    client
        .insert_embedding(speaker_id, &embedding, uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("insert_embedding should succeed");

    let inserted = emb_inserted.lock().await;
    assert_eq!(inserted.len(), 1);
    assert_eq!(inserted[0].0, speaker_id);
}

#[tokio::test]
async fn test_enroll_agent() {
    let agent_id = uuid::Uuid::new_v4();
    let emb_inserted = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let mock = MockAiMemory {
        search_results: vec![],
        created_speaker_id: agent_id,
        speaker_name_set: Arc::new(tokio::sync::Mutex::new(None)),
        embedding_inserted: emb_inserted.clone(),
        memory_upserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    let embedding = vec![0.7; 256];
    let id = client
        .enroll_agent("test-bot", &embedding, uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("enroll_agent should succeed");
    assert_eq!(id, agent_id);

    let inserted = emb_inserted.lock().await;
    assert_eq!(inserted.len(), 1);
}

#[tokio::test]
async fn test_set_speaker_name() {
    let speaker_id = uuid::Uuid::new_v4();
    let name_set = Arc::new(tokio::sync::Mutex::new(None));
    let mock = MockAiMemory {
        search_results: vec![],
        created_speaker_id: uuid::Uuid::nil(),
        speaker_name_set: name_set.clone(),
        embedding_inserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
        memory_upserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    let canonical = client
        .set_speaker_name(speaker_id, "Piper", uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("set_speaker_name should succeed");
    assert_eq!(canonical, speaker_id);

    let recorded = name_set.lock().await;
    assert_eq!(
        recorded.as_ref().map(|(id, n)| (*id, n.as_str())),
        Some((speaker_id, "Piper"))
    );
}

#[tokio::test]
async fn test_upsert_memory() {
    let speaker_id = uuid::Uuid::new_v4();
    let mem_upserted = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let mock = MockAiMemory {
        search_results: vec![],
        created_speaker_id: uuid::Uuid::nil(),
        speaker_name_set: Arc::new(tokio::sync::Mutex::new(None)),
        embedding_inserted: Arc::new(tokio::sync::Mutex::new(Vec::new())),
        memory_upserted: mem_upserted.clone(),
    };
    let (port, _server) = spawn_mock_server(mock).await;
    let client = client(port);

    client
        .upsert_memory(
            speaker_id,
            "user_name",
            json!("Alice"),
            "identity",
            uuid::Uuid::nil(),
            uuid::Uuid::nil(),
        )
        .await
        .expect("upsert_memory should succeed");

    let recorded = mem_upserted.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, speaker_id);
    assert_eq!(recorded[0].1, "user_name");
    assert_eq!(recorded[0].2, json!("Alice"));
    assert_eq!(recorded[0].3, "identity");
}
