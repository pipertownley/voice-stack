use std::sync::Arc;

use audio_pipeline::config::SpeakerIdConfig;
use audio_pipeline::speaker_id::http::HttpVoiceIdentityClient;
use audio_pipeline::speaker_id::{SpeakerRole, VoiceIdentityClient};
use axum::body::Bytes;
use axum::extract::{Path, RawQuery};
use axum::http::HeaderMap;
use axum::routing::{post, put};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;

/// What the fake voice-identity server captured about the last request.
#[derive(Default)]
struct Captured {
    content_type: Option<String>,
    session_id: Option<String>,
    current_speaker: Option<String>,
    body_len: usize,
    query: Option<String>,
    label_body: Option<serde_json::Value>,
    path_speaker_id: Option<String>,
}

type Shared = Arc<tokio::sync::Mutex<Captured>>;

async fn spawn_fake_service(
    identify_response: serde_json::Value,
    label_response: serde_json::Value,
) -> (u16, Shared) {
    let captured: Shared = Arc::default();

    let app = Router::new()
        .route(
            "/identify",
            post({
                let captured = captured.clone();
                move |headers: HeaderMap, body: Bytes| {
                    let captured = captured.clone();
                    let response = identify_response.clone();
                    async move {
                        let mut c = captured.lock().await;
                        c.content_type = headers
                            .get("content-type")
                            .map(|v| v.to_str().unwrap_or_default().to_string());
                        c.session_id = headers
                            .get("x-session-id")
                            .map(|v| v.to_str().unwrap_or_default().to_string());
                        c.current_speaker = headers
                            .get("x-current-speaker")
                            .map(|v| v.to_str().unwrap_or_default().to_string());
                        c.body_len = body.len();
                        Json(response)
                    }
                }
            }),
        )
        .route(
            "/enroll",
            post({
                let captured = captured.clone();
                move |RawQuery(query): RawQuery, headers: HeaderMap, body: Bytes| {
                    let captured = captured.clone();
                    async move {
                        let mut c = captured.lock().await;
                        c.query = query;
                        c.content_type = headers
                            .get("content-type")
                            .map(|v| v.to_str().unwrap_or_default().to_string());
                        c.body_len = body.len();
                        Json(json!({"speaker_id": "7f8ca2ae-24e7-49bf-9a2c-732c9d0c1f66", "merged": false}))
                    }
                }
            }),
        )
        .route(
            "/speakers/{id}/label",
            put({
                let captured = captured.clone();
                move |Path(id): Path<String>, Json(body): Json<serde_json::Value>| {
                    let captured = captured.clone();
                    let response = label_response.clone();
                    async move {
                        let mut c = captured.lock().await;
                        c.path_speaker_id = Some(id);
                        c.label_body = Some(body);
                        Json(response)
                    }
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    (port, captured)
}

fn client(port: u16) -> HttpVoiceIdentityClient {
    HttpVoiceIdentityClient::new(
        reqwest::Client::new(),
        SpeakerIdConfig {
            url: format!("http://127.0.0.1:{port}"),
            timeout_ms: 5000,
        },
    )
}

#[tokio::test]
async fn test_identify_sends_pcm_hint_and_parses_match() {
    let speaker_id = uuid::Uuid::new_v4();
    let (port, captured) = spawn_fake_service(
        json!({
            "speaker_id": speaker_id,
            "role": "user",
            "label": "Alice",
            "verdict": "matched",
            "provisional": false,
            "distance": 0.12,
            "accumulated": true,
            "duration_ms": 1500
        }),
        json!({}),
    )
    .await;

    let session_id = uuid::Uuid::new_v4();
    let hint = uuid::Uuid::new_v4();
    let samples: Vec<i16> = vec![100; 16000];
    let result = client(port)
        .identify(&samples, session_id, uuid::Uuid::new_v4(), Some(hint))
        .await
        .expect("identify should succeed");

    assert_eq!(result.id, speaker_id);
    assert_eq!(result.role, SpeakerRole::User);
    assert_eq!(result.label.as_deref(), Some("Alice"));
    assert!(!result.provisional);
    assert_eq!(result.resolved_from, None);

    let c = captured.lock().await;
    assert_eq!(c.content_type.as_deref(), Some("audio/L16;rate=16000"));
    assert_eq!(c.session_id.as_deref(), Some(session_id.to_string().as_str()));
    assert_eq!(c.current_speaker.as_deref(), Some(hint.to_string().as_str()));
    assert_eq!(c.body_len, samples.len() * 2);
}

#[tokio::test]
async fn test_identify_without_hint_omits_header() {
    let (port, captured) = spawn_fake_service(
        json!({
            "speaker_id": uuid::Uuid::new_v4(),
            "role": "user",
            "label": null,
            "verdict": "new",
            "provisional": true,
            "distance": null,
            "accumulated": true,
            "duration_ms": 900
        }),
        json!({}),
    )
    .await;

    let result = client(port)
        .identify(&[0i16; 100], uuid::Uuid::nil(), uuid::Uuid::nil(), None)
        .await
        .expect("identify should succeed");
    assert!(result.provisional);
    assert_eq!(result.label, None);

    let c = captured.lock().await;
    assert_eq!(c.current_speaker, None);
}

#[tokio::test]
async fn test_identify_parses_resolution() {
    let speaker_id = uuid::Uuid::new_v4();
    let provisional_id = uuid::Uuid::new_v4();
    let (port, _captured) = spawn_fake_service(
        json!({
            "speaker_id": speaker_id,
            "role": "user",
            "label": "Piper",
            "verdict": "matched",
            "provisional": false,
            "distance": 0.2,
            "accumulated": true,
            "duration_ms": 1500,
            "resolved_from": provisional_id
        }),
        json!({}),
    )
    .await;

    let result = client(port)
        .identify(&[0i16; 100], uuid::Uuid::nil(), uuid::Uuid::nil(), None)
        .await
        .expect("identify should succeed");
    assert_eq!(result.id, speaker_id);
    assert_eq!(result.resolved_from, Some(provisional_id));
}

#[tokio::test]
async fn test_identify_parses_agent_role() {
    let (port, _captured) = spawn_fake_service(
        json!({
            "speaker_id": uuid::Uuid::new_v4(),
            "role": "agent",
            "label": "Fable",
            "verdict": "matched",
            "provisional": false,
            "distance": 0.05,
            "accumulated": false,
            "duration_ms": 2000
        }),
        json!({}),
    )
    .await;

    let result = client(port)
        .identify(&[0i16; 100], uuid::Uuid::nil(), uuid::Uuid::nil(), None)
        .await
        .expect("identify should succeed");
    assert_eq!(result.role, SpeakerRole::Agent);
}

#[tokio::test]
async fn test_enroll_sends_role_name_and_pcm() {
    let (port, captured) = spawn_fake_service(json!({}), json!({})).await;

    let samples: Vec<i16> = vec![7; 4800];
    let id = client(port)
        .enroll(SpeakerRole::Agent, "Fable Bot", &samples)
        .await
        .expect("enroll should succeed");
    assert_eq!(
        id,
        "7f8ca2ae-24e7-49bf-9a2c-732c9d0c1f66".parse::<uuid::Uuid>().unwrap()
    );

    let c = captured.lock().await;
    let query = c.query.as_deref().expect("query string present");
    assert!(query.contains("role=agent"), "query was: {query}");
    assert!(query.contains("name=Fable%20Bot") || query.contains("name=Fable+Bot"),
        "query was: {query}");
    assert_eq!(c.content_type.as_deref(), Some("audio/L16;rate=16000"));
    assert_eq!(c.body_len, samples.len() * 2);
}

#[tokio::test]
async fn test_set_label_parses_merge_outcome() {
    let canonical = uuid::Uuid::new_v4();
    let source = uuid::Uuid::new_v4();
    let (port, captured) = spawn_fake_service(
        json!({}),
        json!({"speaker_id": canonical, "merged": true, "merged_from": source}),
    )
    .await;

    let outcome = client(port)
        .set_label(source, "Alice")
        .await
        .expect("set_label should succeed");
    assert_eq!(outcome.canonical_id, canonical);
    assert!(outcome.merged);
    assert_eq!(outcome.merged_from, Some(source));

    let c = captured.lock().await;
    assert_eq!(c.path_speaker_id.as_deref(), Some(source.to_string().as_str()));
    assert_eq!(c.label_body, Some(json!({"label": "Alice"})));
}

#[tokio::test]
async fn test_set_label_no_merge() {
    let id = uuid::Uuid::new_v4();
    let (port, _captured) = spawn_fake_service(
        json!({}),
        json!({"speaker_id": id, "merged": false, "merged_from": null}),
    )
    .await;

    let outcome = client(port).set_label(id, "Alice").await.expect("set_label");
    assert_eq!(outcome.canonical_id, id);
    assert!(!outcome.merged);
    assert_eq!(outcome.merged_from, None);
}

#[tokio::test]
async fn test_merge_posts_to_merge_route() {
    let captured: Shared = Arc::default();
    let app = Router::new().route(
        "/speakers/{source}/merge-into/{target}",
        post({
            let captured = captured.clone();
            move |Path((source, target)): Path<(String, String)>| {
                let captured = captured.clone();
                async move {
                    let mut c = captured.lock().await;
                    c.query = Some(format!("{source}->{target}"));
                    Json(json!({"speaker_id": target, "merged": true}))
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    let source = uuid::Uuid::new_v4();
    let target = uuid::Uuid::new_v4();
    client(port).merge(source, target).await.expect("merge should succeed");

    let c = captured.lock().await;
    assert_eq!(c.query.as_deref(), Some(format!("{source}->{target}").as_str()));
}

#[tokio::test]
async fn test_merge_error_propagates() {
    let result = client(1).merge(uuid::Uuid::new_v4(), uuid::Uuid::new_v4()).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_identify_error_propagates() {
    // No server on this port.
    let result = client(1)
        .identify(&[0i16; 10], uuid::Uuid::nil(), uuid::Uuid::nil(), None)
        .await;
    assert!(result.is_err());
}
