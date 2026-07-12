use std::env;
use std::time::Duration;

use audio_pipeline::config::WhisperConfig;
use audio_pipeline::whisper::WhisperClient;
use audio_pipeline::whisper::openai::OpenAiWhisperClient;
use reqwest::Client;
use uuid::Uuid;

fn square_wave_samples(freq_hz: u32, duration_ms: u32, sample_rate: u32) -> Vec<i16> {
    let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
        * usize::try_from(sample_rate).unwrap_or(usize::MAX))
        / 1000;
    let period = (usize::try_from(sample_rate).unwrap_or(usize::MAX)
        / usize::try_from(freq_hz).unwrap_or(usize::MAX))
    .max(1);
    let half_period = (period / 2).max(1);
    (0..num_samples)
        .map(|i| {
            if (i / half_period) % 2 == 0 {
                10000
            } else {
                -10000
            }
        })
        .collect()
}

#[tokio::test]
async fn test_docker_whisper_transcription() {
    let url = env::var("WHISPER_TEST_URL").unwrap_or_else(|_| "http://127.0.0.1:9000/v1".into());

    // Probe whether docker-whisper is running.
    let probe = Client::new()
        .get(format!("{url}/models"))
        .timeout(Duration::from_secs(2))
        .send()
        .await;

    if probe.is_err() || !probe.expect("probe request should complete").status().is_success() {
        eprintln!("docker-whisper not available at {url}; skipping integration test");
        return;
    }

    let config = WhisperConfig {
        url,
        api_key: None,
        model: "whisper-1".into(),
        language: Some("en".into()),
        timeout_ms: 30000,
        ..Default::default()
    };

    let client = OpenAiWhisperClient::new(Client::new(), config);
    let samples = square_wave_samples(440, 2000, 16000);

    let result = client.transcribe(&samples, 16000, Uuid::nil(), Uuid::nil()).await;

    assert!(
        result.is_ok(),
        "docker-whisper transcription failed: {:?}",
        result.err()
    );
    let transcript = result.expect("transcription should succeed");
    // A sine wave is not speech — the model should return empty or at most
    // a few hallucinated characters. Long output indicates a model problem.
    assert!(
        transcript.text.len() < 200,
        "unexpected long transcription from sine wave ({} chars): {}",
        transcript.text.len(),
        transcript.text,
    );
}
