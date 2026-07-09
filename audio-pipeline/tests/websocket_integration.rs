use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use audio_pipeline::config::Settings;
use audio_pipeline::router;
use audio_pipeline::speaker::MockSpeakerMatcher;
use audio_pipeline::speaker_id::mock::MockSpeakerIdClient;
use audio_pipeline::state::AppState;
use audio_pipeline::upstream::mock::MockUpstreamSender;
use audio_pipeline::upstream::SegmentResult;
use audio_pipeline::whisper::mock::MockWhisperClient;
use futures::SinkExt;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_tungstenite::{connect_async, tungstenite::Message};

fn sine_wave_pcm(freq: f32, duration_secs: f32, sample_rate: u32) -> Vec<u8> {
    let num_samples = (duration_secs * sample_rate as f32) as usize;
    let mut bytes = Vec::with_capacity(num_samples * 2);
    for i in 0..num_samples {
        let t = i as f32 / sample_rate as f32;
        let sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 10000.0;
        bytes.extend_from_slice(&(sample as i16).to_le_bytes());
    }
    bytes
}

fn silence_pcm(duration_secs: f32, sample_rate: u32) -> Vec<u8> {
    let num_samples = (duration_secs * sample_rate as f32) as usize;
    vec![0u8; num_samples * 2]
}

async fn spawn_test_server(upstream_tx: mpsc::UnboundedSender<SegmentResult>) -> SocketAddr {
    let mut settings = Settings::default();
    settings.dev.use_mocks = true;
    let whisper = Arc::new(MockWhisperClient::new("hello from websocket test"));
    let speaker_id = Arc::new(MockSpeakerIdClient::new(vec![0.2; 128]));
    let speaker_matcher = Arc::new(MockSpeakerMatcher::new());
    let upstream = Arc::new(MockUpstreamSender::with_sender(upstream_tx));

    let state = AppState::new(
        settings,
        reqwest::Client::new(),
        whisper,
        speaker_id,
        speaker_matcher,
        upstream,
    );
    let app = router::new(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    addr
}

#[tokio::test]
async fn test_websocket_audio_flow_reaches_upstream() {
    let (upstream_tx, mut upstream_rx) = mpsc::unbounded_channel();
    let addr = spawn_test_server(upstream_tx).await;

    let url = format!("ws://{addr}/ws");
    let (mut ws_stream, _) = connect_async(&url).await.expect("failed to connect");

    let mut audio = Vec::new();
    audio.extend(silence_pcm(0.2, 16000));
    audio.extend(sine_wave_pcm(440.0, 1.0, 16000));
    audio.extend(silence_pcm(0.5, 16000));

    ws_stream
        .send(Message::Binary(audio.into()))
        .await
        .expect("failed to send audio");

    let result = timeout(Duration::from_secs(3), upstream_rx.recv())
        .await
        .expect("timed out waiting for upstream result")
        .expect("upstream channel closed");

    assert_eq!(result.transcript.text, "hello from websocket test");
    assert!(!result.speaker_id.is_nil());

    ws_stream.close(None).await.ok();
}
