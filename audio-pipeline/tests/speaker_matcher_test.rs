use std::sync::Arc;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::{AiMemoryConfig, SpeakerMatcherConfig};
use audio_pipeline::speaker::{AiMemorySpeakerMatcher, SpeakerMatcher};
use axum::extract::Path;
use axum::routing::{post, put};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;
use uuid::Uuid;

async fn spawn_matcher_server(
    match_response: serde_json::Value,
    next_speaker_id: Uuid,
    captured: Arc<tokio::sync::Mutex<Vec<serde_json::Value>>>,
) -> (u16, tokio::task::JoinHandle<()>) {
    let cap = captured.clone();
    let app = Router::new()
        .route("/embeddings/search", post({
            let resp = match_response.clone();
            move |Json(_body): Json<serde_json::Value>| {
                let resp = resp.clone();
                async move { Json(resp) }
            }
        }))
        .route("/speakers/user", post({
            let id = next_speaker_id;
            let cap = cap.clone();
            move || {
                let cap = cap.clone();
                async move {
                    cap.lock().await.push(json!({"endpoint": "create_user"}));
                    Json(json!({"speaker_id": id}))
                }
            }
        }))
        .route("/speakers", post({
            let id = next_speaker_id;
            let cap = cap.clone();
            move |Json(body): Json<serde_json::Value>| {
                let cap = cap.clone();
                async move {
                    cap.lock().await.push(json!({"endpoint": "upsert_speaker", "body": body}));
                    Json(json!({"speaker_id": id}))
                }
            }
        }))
        .route("/speakers/{speaker_id}/embeddings", post({
            let cap = cap.clone();
            move |Path(speaker_id): Path<Uuid>, Json(body): Json<serde_json::Value>| {
                let cap = cap.clone();
                async move {
                    cap.lock().await.push(json!({"endpoint": "insert_embedding", "speaker_id": speaker_id.to_string(), "body": body}));
                    Json(json!({"ok": true}))
                }
            }
        }))
        .route("/speakers/{speaker_id}/name", put({
            let cap = cap.clone();
            move |Path(speaker_id): Path<Uuid>, Json(body): Json<serde_json::Value>| {
                let cap = cap.clone();
                async move {
                    cap.lock().await.push(json!({"endpoint": "set_name", "speaker_id": speaker_id.to_string(), "body": body}));
                    Json(json!({"speaker_id": speaker_id, "merged": false}))
                }
            }
        }))
        .route("/speakers/{speaker_id}/memories", post({
            let cap = cap.clone();
            move |Path(speaker_id): Path<Uuid>, Json(body): Json<serde_json::Value>| {
                let cap = cap.clone();
                async move {
                    cap.lock().await.push(json!({"endpoint": "upsert_memory", "speaker_id": speaker_id.to_string(), "body": body}));
                    Json(json!({"ok": true}))
                }
            }
        }));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind listener");
    let port = listener.local_addr().expect("get local addr").port();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("server should run");
    });
    (port, handle)
}

fn build_matcher(port: u16, threshold: f64) -> AiMemorySpeakerMatcher {
    let client = AiMemoryClient::new(
        reqwest::Client::new(),
        AiMemoryConfig {
            url: format!("http://127.0.0.1:{port}"),
            agent_id: "test".into(),
            timeout_ms: 5000,
        },
    );
    AiMemorySpeakerMatcher::new(
        SpeakerMatcherConfig {
            match_threshold: threshold,
            cache_size: 32,
        },
        client,
    )
}

#[tokio::test]
async fn test_matcher_identify_returns_known_user() {
    let speaker_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(
        json!([{"speaker_id": speaker_id, "speaker_name": "Alice", "speaker_role": "user", "distance": 0.12}]),
        Uuid::nil(),
        captured.clone(),
    )
    .await;

    let matcher = build_matcher(port, 0.5);
    let result = matcher
        .identify(&vec![0.1; 256], Uuid::nil(), Uuid::nil())
        .await
        .expect("identify should succeed");

    assert_eq!(result.id, speaker_id);
    assert_eq!(result.label.as_deref(), Some("Alice"));
    assert!(matches!(
        result.role,
        audio_pipeline::ai_memory::SpeakerRole::User
    ));
}

#[tokio::test]
async fn test_matcher_identify_returns_known_agent() {
    let speaker_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(
        json!([{"speaker_id": speaker_id, "speaker_name": "MyBot", "speaker_role": "agent", "distance": 0.05}]),
        Uuid::nil(),
        captured.clone(),
    )
    .await;

    let matcher = build_matcher(port, 0.5);
    let result = matcher
        .identify(&vec![0.1; 256], Uuid::nil(), Uuid::nil())
        .await
        .expect("identify should succeed");

    assert_eq!(result.id, speaker_id);
    assert_eq!(result.label.as_deref(), Some("MyBot"));
    assert!(matches!(
        result.role,
        audio_pipeline::ai_memory::SpeakerRole::Agent
    ));
}

#[tokio::test]
async fn test_matcher_identify_no_match_creates_user() {
    let new_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(json!([]), new_id, captured.clone()).await;

    let matcher = build_matcher(port, 0.5);
    let result = matcher
        .identify(&vec![0.1; 256], Uuid::nil(), Uuid::nil())
        .await
        .expect("identify should succeed");

    assert_eq!(result.id, new_id);
    assert!(result.label.is_none());
    assert!(matches!(
        result.role,
        audio_pipeline::ai_memory::SpeakerRole::User
    ));

    let calls = captured.lock().await;
    assert!(calls.iter().any(|c| c["endpoint"] == "create_user"));
    assert!(calls.iter().any(|c| c["endpoint"] == "insert_embedding"));
}

#[tokio::test]
async fn test_matcher_enroll_agent() {
    let agent_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(json!([]), agent_id, captured.clone()).await;

    let matcher = build_matcher(port, 0.5);
    let id = matcher
        .enroll_agent(&vec![0.5; 256], "test-bot", Uuid::nil(), Uuid::nil())
        .await
        .expect("enroll_agent should succeed");
    assert_eq!(id, agent_id);

    let calls = captured.lock().await;
    assert!(calls.iter().any(|c| c["endpoint"] == "upsert_speaker"));
    assert!(calls.iter().any(|c| c["endpoint"] == "insert_embedding"));
}

#[tokio::test]
async fn test_matcher_enroll_user() {
    let user_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(json!([]), user_id, captured.clone()).await;

    let matcher = build_matcher(port, 0.5);
    let id = matcher
        .enroll_user(&vec![0.5; 256], "Piper", Uuid::nil(), Uuid::nil())
        .await
        .expect("enroll_user should succeed");
    assert_eq!(id, user_id);

    let calls = captured.lock().await;
    assert!(calls.iter().any(|c| c["endpoint"] == "create_user"));
    assert!(calls.iter().any(|c| c["endpoint"] == "insert_embedding"));
    assert!(calls.iter().any(|c| c["endpoint"] == "set_name"));
}

#[tokio::test]
async fn test_matcher_set_label() {
    let speaker_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(json!([]), Uuid::nil(), captured.clone()).await;

    let matcher = build_matcher(port, 0.5);
    let canonical = matcher
        .set_label(speaker_id, "NewName", Uuid::nil(), Uuid::nil())
        .await
        .expect("set_label should succeed");
    assert_eq!(canonical, speaker_id);

    let calls = captured.lock().await;
    assert!(calls.iter().any(|c| c["endpoint"] == "set_name"));
    assert!(calls.iter().any(|c| c["endpoint"] == "upsert_memory"));
}

#[tokio::test]
async fn test_matcher_accumulate_inserts_embedding() {
    let speaker_id = Uuid::new_v4();
    let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let (port, _server) = spawn_matcher_server(json!([]), Uuid::nil(), captured.clone()).await;

    let matcher = build_matcher(port, 0.5);
    matcher
        .accumulate(
            speaker_id,
            &vec![0.3; 256],
            Uuid::nil(),
            Uuid::nil(),
        )
        .await
        .expect("accumulate should succeed");

    let calls = captured.lock().await;
    assert!(calls.iter().any(|c| c["endpoint"] == "insert_embedding"));
}
