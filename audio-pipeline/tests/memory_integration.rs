use std::env;
use std::time::Duration;

use audio_pipeline::memory::MemoryClient;
use audio_pipeline::config::MemoryConfig;
use reqwest::Client;
use uuid::Uuid;

/// Exercises the memory surface the pipeline still uses: following a voice
/// merge. Un-faked on purpose — `memory_client_test` proves we call the
/// endpoint correctly against a mock, which can never prove the endpoint
/// exists or accepts our payload. This is that proof.
///
/// The name is no longer written from here — it rides on every turn as the
/// speaker label and memory derives it — so the merge is the only memory call
/// the set-label flow makes.
///
/// `#[ignore]` because it talks to whatever graph it is pointed at, and the
/// default is the live one. Merging two unseen speaker ids is a no-op in the
/// graph (both MATCHes miss), so unlike the old set_name version this leaves
/// nothing behind.
///
/// Run deliberately, against a running stack:
///
///     docker compose up -d
///     cargo test -p audio-pipeline -- --ignored
#[tokio::test]
#[ignore = "talks to a live memory graph; run with --ignored"]
async fn test_merge_speakers_live() {
    let url = env::var("MEMORY_TEST_URL").unwrap_or_else(|_| "http://127.0.0.1:3000".into());
    let agent_id =
        env::var("MEMORY_TEST_AGENT_ID").unwrap_or_else(|_| "audio-pipeline-test".into());

    let probe = Client::new()
        .get(format!("{url}/health"))
        .timeout(Duration::from_secs(2))
        .send()
        .await;

    // Fail, don't skip. You asked for this test by name with --ignored; a
    // missing service means it could not run, and "could not run" reported as
    // green is the lie this file used to tell.
    if probe.is_err() || !probe.expect("probe request should complete").status().is_success() {
        panic!("memory unreachable at {url} — start the stack (docker compose up -d) or set MEMORY_TEST_URL");
    }

    let config = MemoryConfig {
        url,
        agent_id,
        timeout_ms: 10000,
    };
    let client = MemoryClient::new(Client::new(), config);

    // Speaker ids are opaque to memory — no speakers table, no FK.
    let source = Uuid::new_v4();
    let target = Uuid::new_v4();

    client
        .merge_speakers(source, target, Uuid::nil(), Uuid::nil())
        .await
        .expect("merge_speakers should succeed");
}
