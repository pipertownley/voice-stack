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

/// Needs a real Whisper. It reads only — nothing to dirty — but it used to
/// print "skipping" and pass, which reports "I tested nothing" as green.
/// Ignored by default so a skip is called a skip, and a failure to reach the
/// service is a failure once you have asked for it by name:
///
///     cargo test -p audio-pipeline -- --ignored
#[tokio::test]
#[ignore = "needs a live Whisper; run with --ignored"]
async fn test_docker_whisper_transcription() {
    // Defaults match docker-compose, where Whisper lives. The old default was
    // 127.0.0.1:9000 — nothing listens there, so the probe always failed and
    // the test always "passed" without transcribing a syllable.
    let url =
        env::var("WHISPER_TEST_URL").unwrap_or_else(|_| "http://riptide.local:9000/v1".into());
    let api_key = env::var("WHISPER_TEST_API_KEY").unwrap_or_else(|_| "whisper-local".into());

    let probe = Client::new()
        .get(format!("{url}/models"))
        .bearer_auth(&api_key)
        .timeout(Duration::from_secs(2))
        .send()
        .await;

    if probe.is_err() || !probe.expect("probe request should complete").status().is_success() {
        panic!(
            "whisper unreachable at {url} — set WHISPER_TEST_URL / WHISPER_TEST_API_KEY, or start it"
        );
    }

    let config = WhisperConfig {
        url,
        api_key: Some(api_key),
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
    // A square wave is not speech — the model should return empty or at most
    // a few hallucinated characters. Long output indicates a model problem.
    // The real value here is the seam: that the client reaches Whisper, the
    // request shape is accepted, and the response parses.
    assert!(
        transcript.text.len() < 200,
        "unexpected long transcription from sine wave ({} chars): {}",
        transcript.text.len(),
        transcript.text,
    );
}
