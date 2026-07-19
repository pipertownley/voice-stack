use audio_pipeline::config::UpstreamConfig;
use audio_pipeline::upstream::http::HttpUpstreamSender;
use audio_pipeline::upstream::{AgentStreamEvent, SegmentResult, UpstreamSender};
use audio_pipeline::whisper::Transcript;
use axum::body::Body;
use axum::http::{header, HeaderMap, Response};
use axum::routing::post;
use axum::Router;
use futures::StreamExt;
use tokio::net::TcpListener;
use uuid::Uuid;

fn segment_result() -> SegmentResult {
    SegmentResult {
        session_id: Uuid::new_v4(),
        turn_id: Uuid::new_v4(),
        transcript: Transcript {
            text: "hello".into(),
            no_speech_prob: None,
            avg_logprob: None,
            compression_ratio: None,
        },
        speaker_id: Uuid::new_v4(),
        speaker_label: Some("Alice".into()),
        trusted: true,
        seg_start_epoch_ms: 0,
        seg_start: std::time::Instant::now(),
        agent_profile_id: None,
        thinking_enabled_override: None,
        reasoning_effort_override: None,
    }
}

fn sender(port: u16, streaming: bool) -> HttpUpstreamSender {
    HttpUpstreamSender::new(
        reqwest::Client::new(),
        UpstreamConfig {
            url: format!("http://127.0.0.1:{port}/"),
            timeout_ms: 5000,
            api_key: None,
            streaming,
        },
    )
}

async fn spawn_server(app: Router) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind listener");
    let port = listener.local_addr().expect("get local addr").port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("server should run");
    });
    port
}

#[tokio::test]
async fn ndjson_events_arrive_in_order() {
    let app = Router::new().route(
        "/",
        post(|headers: HeaderMap| async move {
            assert!(headers
                .get(header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("application/x-ndjson")));
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, std::io::Error>>(8);
            tokio::spawn(async move {
                let lines = [
                    "{\"type\":\"delta\",\"text\":\"Hello \"}\n",
                    "{\"type\":\"tool_call\",\"name\":\"recall_topic\",\"arguments\":\"{}\",\"result\":\"ok\"}\n",
                    "{\"type\":\"delta\",\"text\":\"world.\"}\n",
                    "{\"type\":\"final\",\"text\":\"Hello world.\",\"thinking\":null,\"tool_calls\":null}\n",
                ];
                for line in lines {
                    let _ = tx.send(Ok(line.to_string())).await;
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
            });
            let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
            Response::builder()
                .header(header::CONTENT_TYPE, "application/x-ndjson")
                .body(body)
                .expect("building response should succeed")
        }),
    );
    let port = spawn_server(app).await;

    let mut stream = sender(port, true)
        .send_stream(segment_result())
        .await
        .expect("send_stream should succeed");

    let mut kinds = Vec::new();
    let mut deltas = Vec::new();
    while let Some(event) = stream.next().await {
        match event.expect("event should parse") {
            AgentStreamEvent::Delta { text } => {
                kinds.push("delta");
                deltas.push(text);
            }
            AgentStreamEvent::ToolCall { name, .. } => {
                kinds.push("tool_call");
                assert_eq!(name, "recall_topic");
            }
            AgentStreamEvent::Final { text, .. } => {
                kinds.push("final");
                assert_eq!(text, "Hello world.");
            }
            AgentStreamEvent::Error { .. } => kinds.push("error"),
        }
    }
    assert_eq!(kinds, ["delta", "tool_call", "delta", "final"]);
    assert_eq!(deltas.concat(), "Hello world.");
}

#[tokio::test]
async fn plain_json_response_falls_back_to_single_final() {
    let app = Router::new().route(
        "/",
        post(|| async {
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    "{\"text\":\"whole answer\",\"thinking\":\"t\",\"tool_calls\":null}",
                ))
                .expect("building response should succeed")
        }),
    );
    let port = spawn_server(app).await;

    let mut stream = sender(port, true)
        .send_stream(segment_result())
        .await
        .expect("send_stream should succeed");

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event should parse"));
    }
    assert_eq!(events.len(), 1);
    match &events[0] {
        AgentStreamEvent::Final { text, thinking, .. } => {
            assert_eq!(text, "whole answer");
            assert_eq!(thinking.as_deref(), Some("t"));
        }
        other => panic!("expected final, got {other:?}"),
    }
}

#[tokio::test]
async fn streaming_disabled_omits_accept_header() {
    let app = Router::new().route(
        "/",
        post(|headers: HeaderMap| async move {
            let accept = headers
                .get(header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_string();
            assert!(!accept.contains("application/x-ndjson"), "accept was {accept}");
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{\"text\":\"plain\"}"))
                .expect("building response should succeed")
        }),
    );
    let port = spawn_server(app).await;

    let mut stream = sender(port, false)
        .send_stream(segment_result())
        .await
        .expect("send_stream should succeed");

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event should parse"));
    }
    assert_eq!(events.len(), 1);
    match &events[0] {
        AgentStreamEvent::Final { text, .. } => assert_eq!(text, "plain"),
        other => panic!("expected final, got {other:?}"),
    }
}

#[tokio::test]
async fn unparseable_lines_are_skipped() {
    let app = Router::new().route(
        "/",
        post(|| async {
            let body = "not json\n{\"type\":\"delta\",\"text\":\"ok\"}\n{\"type\":\"final\",\"text\":\"ok\"}";
            Response::builder()
                .header(header::CONTENT_TYPE, "application/x-ndjson")
                .body(Body::from(body))
                .expect("building response should succeed")
        }),
    );
    let port = spawn_server(app).await;

    let mut stream = sender(port, true)
        .send_stream(segment_result())
        .await
        .expect("send_stream should succeed");

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event should parse"));
    }
    // bad line skipped; final without trailing newline still parsed
    assert_eq!(events.len(), 2);
    assert!(matches!(&events[0], AgentStreamEvent::Delta { text } if text == "ok"));
    assert!(matches!(&events[1], AgentStreamEvent::Final { text, .. } if text == "ok"));
}
