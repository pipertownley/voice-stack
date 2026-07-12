use std::env;
use std::time::Duration;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::AiMemoryConfig;
use reqwest::Client;
use uuid::Uuid;

#[tokio::test]
async fn test_ai_memory_speaker_lifecycle() {
    let url = env::var("AI_MEMORY_TEST_URL").unwrap_or_else(|_| "http://127.0.0.1:3000".into());
    let agent_id =
        env::var("AI_MEMORY_TEST_AGENT_ID").unwrap_or_else(|_| "audio-pipeline-test".into());

    let probe = Client::new()
        .get(format!("{url}/health"))
        .timeout(Duration::from_secs(2))
        .send()
        .await;

    if probe.is_err() || !probe.expect("probe request should complete").status().is_success() {
        eprintln!("ai-memory not available at {url}; skipping integration test");
        return;
    }

    let config = AiMemoryConfig {
        url,
        agent_id,
        timeout_ms: 10000,
    };

    let client = AiMemoryClient::new(Client::new(), config);

    let embedding: Vec<f32> = (0..256u16).map(|i| f32::from(i) / 256.0).collect();

    let speaker_id = client
        .enroll_agent("test-agent", &embedding, Uuid::nil(), Uuid::nil())
        .await
        .expect("enroll agent failed");

    let result = client
        .identify_speaker(&embedding, Some(0.1), Uuid::nil(), Uuid::nil())
        .await
        .expect("identify failed");

    assert!(result.is_some(), "expected a match");
    let match_result = result.expect("checked is_some above");
    assert_eq!(match_result.speaker_id, speaker_id);
    assert_eq!(match_result.speaker_role, "agent");

    let id2 = client
        .enroll_agent("test-agent", &embedding, Uuid::nil(), Uuid::nil())
        .await
        .expect("second enroll failed");
    assert_eq!(id2, speaker_id, "same agent name should dedup");
}
