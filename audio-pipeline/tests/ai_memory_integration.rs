use std::env;
use std::time::Duration;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::AiMemoryConfig;
use reqwest::Client;
use serde_json::json;
use uuid::Uuid;

/// Exercises the surviving ai-memory surface the pipeline uses: storing a
/// fact and following a speaker merge. Skips when the service isn't running.
#[tokio::test]
async fn test_ai_memory_memory_and_merge() {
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

    // A pre-carve-out ai-memory still serves /embeddings/search and enforces
    // FK constraints on speaker ids; this test only holds for the new surface.
    let legacy_probe = Client::new()
        .post(format!("{url}/embeddings/search"))
        .json(&json!({"embedding": vec![0.0f32; 192], "limit": 1}))
        .timeout(Duration::from_secs(2))
        .send()
        .await;
    if let Ok(resp) = legacy_probe {
        if resp.status() != reqwest::StatusCode::NOT_FOUND {
            eprintln!("legacy ai-memory detected at {url}; skipping integration test");
            return;
        }
    }

    let config = AiMemoryConfig {
        url,
        agent_id,
        timeout_ms: 10000,
    };
    let client = AiMemoryClient::new(Client::new(), config);

    // Speaker ids are opaque to ai-memory now — no speakers table, no FK.
    let source = Uuid::new_v4();
    let target = Uuid::new_v4();

    client
        .upsert_memory(
            source,
            "user_name",
            json!("integration-test"),
            "identity",
            Uuid::nil(),
            Uuid::nil(),
        )
        .await
        .expect("upsert_memory for an unseen speaker id should succeed");

    client
        .merge_speakers(source, target, Uuid::nil(), Uuid::nil())
        .await
        .expect("merge_speakers should succeed");
}
