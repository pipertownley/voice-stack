use std::env;
use std::time::Duration;

use audio_pipeline::config::WhisperConfig;
use audio_pipeline::whisper::openai::OpenAiWhisperClient;
use audio_pipeline::whisper::WhisperClient;
use reqwest::Client;

fn sine_wave_samples(freq: f32, duration_secs: f32, sample_rate: u32) -> Vec<i16> {
    let num_samples = (duration_secs * sample_rate as f32) as usize;
    (0..num_samples)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            let sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 10000.0;
            sample as i16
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

    if probe.is_err() || !probe.unwrap().status().is_success() {
        eprintln!("docker-whisper not available at {url}; skipping integration test");
        return;
    }

    let config = WhisperConfig {
        url,
        api_key: None,
        model: "whisper-1".into(),
        language: Some("en".into()),
        timeout_ms: 30000,
    };

    let client = OpenAiWhisperClient::new(Client::new(), config);
    let samples = sine_wave_samples(440.0, 2.0, 16000);

    let result = client.transcribe(&samples, 16000).await;

    assert!(
        result.is_ok(),
        "docker-whisper transcription failed: {:?}",
        result.err()
    );
    let transcript = result.unwrap();
    // A sine wave is not speech — the model should return empty or at most
    // a few hallucinated characters. Long output indicates a model problem.
    assert!(
        transcript.text.len() < 200,
        "unexpected long transcription from sine wave ({} chars): {}",
        transcript.text.len(),
        transcript.text,
    );
}
