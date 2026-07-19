use std::net::SocketAddr;
use std::sync::Arc;

use audio_pipeline::actors::agent::AgentActor;
use audio_pipeline::actors::asr::AsrActor;
use audio_pipeline::actors::speaker_id::SpeakerIdActor;
use audio_pipeline::actors::tts::TtsActor;
use audio_pipeline::actors::vad::VadActor;
use audio_pipeline::memory::MemoryClient;
use audio_pipeline::config::{MemoryConfig, Settings, SpeakerIdConfig};
use audio_pipeline::router;
use audio_pipeline::speaker_id::http::HttpVoiceIdentityClient;
use audio_pipeline::state::AppState;
use audio_pipeline::upstream::mock::MockUpstreamSender;
use audio_pipeline::whisper::mock::MockWhisperClient;
use axum::extract::Path;
use axum::routing::{post, put};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::Mutex;

/// Ordered log of the calls the two fake backends received.
type CallLog = Arc<Mutex<Vec<String>>>;

async fn spawn_fake_voice_identity(
    label_response: serde_json::Value,
    log: CallLog,
) -> u16 {
    let app = Router::new().route(
        "/speakers/{id}/label",
        put(move |Path(id): Path<String>, Json(body): Json<serde_json::Value>| {
            let log = log.clone();
            let response = label_response.clone();
            async move {
                log.lock().await.push(format!("voice.label {id} {}", body["label"]));
                Json(response)
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    port
}

async fn spawn_fake_memory(log: CallLog, fail_merge: bool) -> u16 {
    let merge_log = log.clone();
    let confirm_log = log.clone();
    let app = Router::new()
        .route(
            "/speakers/{source}/merge-into/{target}",
            post(move |Path((source, target)): Path<(String, String)>| {
                let log = merge_log.clone();
                async move {
                    log.lock().await.push(format!("memory.merge {source} -> {target}"));
                    if fail_merge {
                        (axum::http::StatusCode::INTERNAL_SERVER_ERROR, Json(json!({})))
                    } else {
                        (axum::http::StatusCode::OK, Json(json!(())))
                    }
                }
            }),
        )
        .route(
            "/speakers/{id}/confirm",
            post(move |Path(id): Path<String>| {
                let log = confirm_log.clone();
                async move {
                    log.lock().await.push(format!("memory.confirm {id}"));
                    (axum::http::StatusCode::OK, Json(json!({"status": "ok", "statements": 0})))
                }
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    port
}

/// Real router + real HTTP clients, fake voice-identity and memory
/// backends. `use_mocks` is false in settings so the set-label handler
/// performs the memory orchestration; the VAD actor still gets a mock
/// config so no ONNX model is needed.
async fn spawn_pipeline(voice_port: u16, memory_port: u16) -> SocketAddr {
    let mut settings = Settings::default();
    settings.dev.use_mocks = false;
    settings.speaker_id = SpeakerIdConfig {
        url: format!("http://127.0.0.1:{voice_port}"),
        timeout_ms: 5000,
    };
    settings.memory = MemoryConfig {
        url: format!("http://127.0.0.1:{memory_port}"),
        agent_id: "test".into(),
        timeout_ms: 5000,
    };

    let http = reqwest::Client::new();
    let voice_identity = Arc::new(HttpVoiceIdentityClient::new(
        http.clone(),
        settings.speaker_id.clone(),
    ));
    let memory = Arc::new(MemoryClient::new(http.clone(), settings.memory.clone()));
    let whisper = Arc::new(MockWhisperClient::new("unused"));
    let upstream = Arc::new(MockUpstreamSender::new());

    let mut vad_dev = settings.dev.clone();
    vad_dev.use_mocks = true;
    let vad = VadActor::start(settings.vad.clone(), vad_dev).expect("vad actor");
    let asr = AsrActor::start(whisper.clone());
    let speaker_id_actor = SpeakerIdActor::start(voice_identity.clone());
    let agent = AgentActor::start(upstream.clone());
    let tts = TtsActor::start(http.clone(), &settings.tts);

    let state = AppState {
        settings,
        http_client: http,
        whisper,
        voice_identity,
        memory,
        upstream,
        vad,
        asr,
        speaker_id_actor,
        agent,
        tts,
    };

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        axum::serve(listener, router::new(state)).await.expect("serve");
    });
    addr
}

#[tokio::test]
async fn test_set_label_merge_orchestration() {
    let canonical = uuid::Uuid::new_v4();
    let source = uuid::Uuid::new_v4();
    let log: CallLog = Arc::default();

    let voice_port = spawn_fake_voice_identity(
        json!({"speaker_id": canonical, "merged": true, "merged_from": source}),
        log.clone(),
    )
    .await;
    let memory_port = spawn_fake_memory(log.clone(), false).await;
    let addr = spawn_pipeline(voice_port, memory_port).await;

    let resp = reqwest::Client::new()
        .post(format!("http://{addr}/speakers/set-label"))
        .json(&json!({"speaker_id": source, "label": "Alice"}))
        .send()
        .await
        .expect("request should complete");

    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.expect("json body");
    // Same shape the agent parses today.
    assert_eq!(body["ok"], json!(true));
    assert_eq!(body["speaker_id"], json!(canonical));
    assert_eq!(body["merged"], json!(true));

    let calls = log.lock().await;
    assert_eq!(
        calls.as_slice(),
        &[
            format!("voice.label {source} \"Alice\""),
            format!("memory.merge {source} -> {canonical}"),
        ]
    );
}

#[tokio::test]
async fn test_set_label_without_merge_confirms_speaker() {
    let id = uuid::Uuid::new_v4();
    let log: CallLog = Arc::default();

    let voice_port = spawn_fake_voice_identity(
        json!({"speaker_id": id, "merged": false, "merged_from": null}),
        log.clone(),
    )
    .await;
    let memory_port = spawn_fake_memory(log.clone(), false).await;
    let addr = spawn_pipeline(voice_port, memory_port).await;

    let resp = reqwest::Client::new()
        .post(format!("http://{addr}/speakers/set-label"))
        .json(&json!({"speaker_id": id, "label": "Alice"}))
        .send()
        .await
        .expect("request should complete");

    assert_eq!(resp.status(), 200);
    let calls = log.lock().await;
    // Not merged -> the speaker just became permanent. Confirm them so memory
    // forms the facts that piled up while they were provisional.
    assert_eq!(
        calls.as_slice(),
        &[
            format!("voice.label {id} \"Alice\""),
            format!("memory.confirm {id}"),
        ]
    );
}

#[tokio::test]
async fn test_set_label_memory_merge_failure_returns_500_with_canonical_id() {
    let canonical = uuid::Uuid::new_v4();
    let source = uuid::Uuid::new_v4();
    let log: CallLog = Arc::default();

    let voice_port = spawn_fake_voice_identity(
        json!({"speaker_id": canonical, "merged": true, "merged_from": source}),
        log.clone(),
    )
    .await;
    let memory_port = spawn_fake_memory(log.clone(), true).await;
    let addr = spawn_pipeline(voice_port, memory_port).await;

    let resp = reqwest::Client::new()
        .post(format!("http://{addr}/speakers/set-label"))
        .json(&json!({"speaker_id": source, "label": "Alice"}))
        .send()
        .await
        .expect("request should complete");

    assert_eq!(resp.status(), 500);
    let body: serde_json::Value = resp.json().await.expect("json body");
    // The voice merge already happened; the canonical id is surfaced so the
    // caller can retry against it.
    assert_eq!(body["speaker_id"], json!(canonical));
}
