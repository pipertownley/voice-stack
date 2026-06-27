use std::env;
use std::time::Duration;

use audio_pipeline::ai_memory::{AiMemoryClient, SpeakerRole};
use audio_pipeline::config::AiMemoryConfig;
use reqwest::Client;

#[tokio::test]
async fn test_ai_memory_voice_profile_lifecycle() {
    let url = env::var("AI_MEMORY_TEST_URL").unwrap_or_else(|_| "http://127.0.0.1:3000".into());
    let agent_id = env::var("AI_MEMORY_TEST_AGENT_ID").unwrap_or_else(|_| "audio-pipeline-test".into());

    // Probe ai-memory health.
    let probe = Client::new()
        .get(format!("{url}/health"))
        .timeout(Duration::from_secs(2))
        .send()
        .await;

    if probe.is_err() || !probe.unwrap().status().is_success() {
        eprintln!("ai-memory not available at {url}; skipping integration test");
        return;
    }

    let config = AiMemoryConfig {
        url,
        agent_id,
        timeout_ms: 10000,
    };

    let client = AiMemoryClient::new(Client::new(), config);
    client.ensure_store().await.expect("ensure store failed");

    let embedding: Vec<f32> = (0..128).map(|i| i as f32 / 128.0).collect();

    let id = client
        .insert_profile(embedding.clone(), SpeakerRole::Agent, Some("test-agent".into()))
        .await
        .expect("insert failed");

    let matches = client
        .search(&embedding, 1, Some(0.1))
        .await
        .expect("search failed");

    assert!(!matches.is_empty(), "expected a match");
    assert_eq!(matches[0].id, id);
    assert_eq!(matches[0].data.role, SpeakerRole::Agent);
}
