use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use audio_pipeline::actors::agent::AgentActor;
use audio_pipeline::actors::asr::AsrActor;
use audio_pipeline::actors::speaker_id::SpeakerIdActor;
use audio_pipeline::actors::tts::TtsActor;
use audio_pipeline::actors::vad::VadActor;
use audio_pipeline::config::Settings;
use audio_pipeline::router;
use audio_pipeline::speaker::MockSpeakerMatcher;
use audio_pipeline::speaker_id::mock::MockSpeakerIdClient;
use audio_pipeline::state::AppState;
use audio_pipeline::upstream::SegmentResult;
use audio_pipeline::upstream::mock::MockUpstreamSender;
use audio_pipeline::whisper::mock::MockWhisperClient;
use futures::SinkExt;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_tungstenite::{connect_async, tungstenite::Message};

fn square_wave_pcm(freq_hz: u32, duration_ms: u32, sample_rate: u32) -> Vec<u8> {
    let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
        * usize::try_from(sample_rate).unwrap_or(usize::MAX))
        / 1000;
    let period = (usize::try_from(sample_rate).unwrap_or(usize::MAX)
        / usize::try_from(freq_hz).unwrap_or(usize::MAX))
    .max(1);
    let half_period = (period / 2).max(1);
    let mut bytes = Vec::with_capacity(num_samples * 2);
    for i in 0..num_samples {
        let sample: i16 = if (i / half_period) % 2 == 0 {
            10000
        } else {
            -10000
        };
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

fn silence_pcm(duration_ms: u32, sample_rate: u32) -> Vec<u8> {
    let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
        * usize::try_from(sample_rate).unwrap_or(usize::MAX))
        / 1000;
    vec![0u8; num_samples * 2]
}

async fn spawn_test_server(upstream_tx: mpsc::UnboundedSender<SegmentResult>) -> SocketAddr {
    let mut settings = Settings::default();
    settings.dev.use_mocks = true;
    settings.vad.audio_in_ring_ms = 3000;

    let whisper = Arc::new(MockWhisperClient::new("hello from websocket test"));
    let speaker_id = Arc::new(MockSpeakerIdClient::new(vec![0.2; 128]));
    let speaker_matcher = Arc::new(MockSpeakerMatcher::new());
    let upstream = Arc::new(MockUpstreamSender::with_sender(upstream_tx));

    let http = reqwest::Client::new();
    let vad = VadActor::start(settings.vad.clone(), settings.dev.clone()).unwrap();
    let asr = AsrActor::start(whisper.clone());
    let speaker_id_actor = SpeakerIdActor::start(
        speaker_id.clone(),
        speaker_matcher.clone(),
        settings.embedding.min_duration_ms,
    );
    let agent = AgentActor::start(upstream.clone());
    let tts = TtsActor::start(http.clone(), &settings.tts);

    let state = AppState {
        settings,
        http_client: http,
        whisper,
        speaker_id,
        speaker_matcher,
        upstream,
        vad,
        asr,
        speaker_id_actor,
        agent,
        tts,
    };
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

    let url = format!("ws://{addr}/ws?session_id={}", uuid::Uuid::new_v4());
    let (mut ws_stream, _) = connect_async(&url).await.expect("failed to connect");

    let mut audio = Vec::new();
    audio.extend(silence_pcm(200, 16000));
    audio.extend(square_wave_pcm(440, 1000, 16000));
    audio.extend(silence_pcm(500, 16000));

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
