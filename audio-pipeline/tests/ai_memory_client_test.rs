use std::sync::Arc;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::AiMemoryConfig;
use axum::extract::Path;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;

type MemoryRecord = (uuid::Uuid, String, serde_json::Value, String);
type MergeRecord = (uuid::Uuid, uuid::Uuid);

async fn spawn_mock_server(
    memories: Arc<tokio::sync::Mutex<Vec<MemoryRecord>>>,
    merges: Arc<tokio::sync::Mutex<Vec<MergeRecord>>>,
) -> u16 {
    let app = Router::new()
        .route(
            "/speakers/{speaker_id}/memories",
            post({
                let memories = memories.clone();
                move |Path(speaker_id): Path<uuid::Uuid>, Json(body): Json<serde_json::Value>| {
                    let memories = memories.clone();
                    async move {
                        let key = body["key"].as_str().expect("key field present").to_string();
                        let content = body["content"].clone();
                        let category = body["category"].as_str().unwrap_or("general").to_string();
                        memories.lock().await.push((speaker_id, key, content, category));
                        Json(json!({"ok": true}))
                    }
                }
            }),
        )
        .route(
            "/speakers/{source_id}/merge-into/{target_id}",
            post({
                let merges = merges.clone();
                move |Path((source_id, target_id)): Path<(uuid::Uuid, uuid::Uuid)>| {
                    let merges = merges.clone();
                    async move {
                        merges.lock().await.push((source_id, target_id));
                        Json(json!(()))
                    }
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind listener");
    let port = listener.local_addr().expect("get local addr").port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("server should run");
    });
    port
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
async fn test_upsert_memory() {
    let memories = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let merges = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let port = spawn_mock_server(memories.clone(), merges).await;

    let speaker_id = uuid::Uuid::new_v4();
    client(port)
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

    let recorded = memories.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, speaker_id);
    assert_eq!(recorded[0].1, "user_name");
    assert_eq!(recorded[0].2, json!("Alice"));
    assert_eq!(recorded[0].3, "identity");
}

#[tokio::test]
async fn test_merge_speakers() {
    let memories = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let merges = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let port = spawn_mock_server(memories, merges.clone()).await;

    let source = uuid::Uuid::new_v4();
    let target = uuid::Uuid::new_v4();
    client(port)
        .merge_speakers(source, target, uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("merge_speakers should succeed");

    let recorded = merges.lock().await;
    assert_eq!(recorded.as_slice(), &[(source, target)]);
}

#[tokio::test]
async fn test_merge_speakers_error_propagates() {
    // No server listening.
    let result = client(1)
        .merge_speakers(
            uuid::Uuid::new_v4(),
            uuid::Uuid::new_v4(),
            uuid::Uuid::nil(),
            uuid::Uuid::nil(),
        )
        .await;
    assert!(result.is_err());
}
