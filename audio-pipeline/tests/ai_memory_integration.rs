use std::env;
use std::time::Duration;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::AiMemoryConfig;
use reqwest::Client;
use serde_json::json;
use uuid::Uuid;

/// Exercises the ai-memory surface the pipeline uses: storing the speaker's
/// name and following a merge. Un-faked on purpose — `ai_memory_client_test`
/// proves we call the endpoints correctly against a mock, which can never
/// prove the endpoints exist or accept our payloads. This is that proof.
///
/// `#[ignore]` because it **writes to whatever graph it is pointed at**, and
/// the default is the live one. A plain `cargo test` left an
/// `integration-test` User behind on every single run; five of them
/// accumulated in a real database before anyone noticed, because a passing
/// suite says nothing about what it did on the way.
///
/// Run deliberately, against a graph you are willing to dirty:
///
///     docker compose up -d
///     cargo test -p audio-pipeline -- --ignored
///
/// It does NOT clean up after itself, and cannot: memory-service exposes no
/// delete. Each deliberate run leaves one User named `integration-test`,
/// removable with
///
///     MATCH (u:User) WHERE u.attributes_json CONTAINS 'integration-test'
///     DETACH DELETE u
#[tokio::test]
#[ignore = "writes to a live ai-memory graph; run with --ignored"]
async fn test_ai_memory_memory_and_merge() {
    let url = env::var("AI_MEMORY_TEST_URL").unwrap_or_else(|_| "http://127.0.0.1:3000".into());
    let agent_id =
        env::var("AI_MEMORY_TEST_AGENT_ID").unwrap_or_else(|_| "audio-pipeline-test".into());

    let probe = Client::new()
        .get(format!("{url}/health"))
        .timeout(Duration::from_secs(2))
        .send()
        .await;

    // Fail, don't skip. You asked for this test by name with --ignored; a
    // missing service means it could not run, and "could not run" reported as
    // green is the lie this file used to tell.
    if probe.is_err() || !probe.expect("probe request should complete").status().is_success() {
        panic!("ai-memory unreachable at {url} — start the stack (docker compose up -d) or set AI_MEMORY_TEST_URL");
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
