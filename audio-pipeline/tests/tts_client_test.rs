use audio_pipeline::config::TtsConfig;
use audio_pipeline::tts::TtsClient;
use axum::routing::post;
use axum::{Json, Router};
use futures::StreamExt;
use tokio::net::TcpListener;
use uuid::Uuid;

async fn spawn_tts_server() -> (u16, tokio::task::JoinHandle<()>) {
    let app = Router::new().route(
        "/v1/audio/speech",
        post(|Json(_body): Json<serde_json::Value>| async move {
            let pcm: Vec<u8> = (0..48000u16)
                .flat_map(|i| i16::try_from(i).unwrap_or(0).to_le_bytes())
                .collect();
            axum::http::Response::builder()
                .header("content-type", "audio/pcm")
                .body(axum::body::Body::from(pcm))
                .expect("building response should succeed")
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind listener");
    let port = listener.local_addr().expect("get local addr").port();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("server should run");
    });
    (port, handle)
}

fn tts_client(port: u16) -> TtsClient {
    TtsClient::new(
        reqwest::Client::new(),
        TtsConfig {
            url: format!("http://127.0.0.1:{port}"),
            timeout_ms: 5000,
            voice: "test_voice".into(),
            ..Default::default()
        },
    )
}

#[tokio::test]
async fn test_synthesize_to_buffer() {
    let (port, _server) = spawn_tts_server().await;
    let client = tts_client(port);

    let buffer = client
        .synthesize_to_buffer("hello", None, Uuid::nil(), Uuid::nil())
        .await
        .expect("synthesize_to_buffer should succeed");
    assert!(!buffer.is_empty());
}

#[tokio::test]
async fn test_synthesize_stream() {
    let (port, _server) = spawn_tts_server().await;
    let client = tts_client(port);

    let mut stream = client
        .synthesize("hello", None, Uuid::nil(), Uuid::nil())
        .await
        .expect("synthesize should succeed");
    let mut count = 0;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.expect("stream chunk should be ok");
        count += chunk.len();
    }
    assert!(count > 0);
}
