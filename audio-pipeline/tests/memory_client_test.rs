use std::sync::Arc;

use audio_pipeline::memory::MemoryClient;
use audio_pipeline::config::MemoryConfig;
use axum::extract::Path;
use axum::routing::{post, put};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;

// (speaker_id, name) — a name is a property on the speaker now, not a
// key/content/category "memory".
type NameRecord = (uuid::Uuid, String);
type MergeRecord = (uuid::Uuid, uuid::Uuid);

async fn spawn_mock_server(
    names: Arc<tokio::sync::Mutex<Vec<NameRecord>>>,
    merges: Arc<tokio::sync::Mutex<Vec<MergeRecord>>>,
) -> u16 {
    let app = Router::new()
        .route(
            "/speakers/{speaker_id}/name",
            put({
                let names = names.clone();
                move |Path(speaker_id): Path<uuid::Uuid>, Json(body): Json<serde_json::Value>| {
                    let names = names.clone();
                    async move {
                        let name = body["name"].as_str().expect("name field present").to_string();
                        names.lock().await.push((speaker_id, name));
                        Json(json!({"status": "ok"}))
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

fn client(port: u16) -> MemoryClient {
    MemoryClient::new(
        reqwest::Client::new(),
        MemoryConfig {
            url: format!("http://127.0.0.1:{port}"),
            agent_id: "test-agent".into(),
            timeout_ms: 5000,
        },
    )
}

#[tokio::test]
async fn test_set_name() {
    let names = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let merges = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let port = spawn_mock_server(names.clone(), merges).await;

    let speaker_id = uuid::Uuid::new_v4();
    client(port)
        .set_name(speaker_id, "Alice", uuid::Uuid::nil(), uuid::Uuid::nil())
        .await
        .expect("set_name should succeed");

    let recorded = names.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, speaker_id);
    assert_eq!(recorded[0].1, "Alice");
}

#[tokio::test]
async fn test_merge_speakers() {
    let names = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let merges = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let port = spawn_mock_server(names, merges.clone()).await;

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
