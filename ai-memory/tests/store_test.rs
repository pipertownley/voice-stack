use std::time::Duration;

use ai_memory::store::{ConversationTurn, PostgresStorage, StorageBackend};
use serde_json::json;
use testcontainers::{
    ContainerAsync, GenericImage, ImageExt,
    core::{IntoContainerPort, WaitFor},
    runners::AsyncRunner,
};
use uuid::Uuid;

async fn setup() -> (ContainerAsync<GenericImage>, PostgresStorage) {
    let container = GenericImage::new("pgvector/pgvector", "pg17")
        .with_exposed_port(5432.tcp())
        .with_wait_for(WaitFor::message_on_stdout(
            "database system is ready to accept connections",
        ))
        .with_env_var("POSTGRES_USER", "test")
        .with_env_var("POSTGRES_PASSWORD", "test")
        .with_env_var("POSTGRES_DB", "test_db")
        .start()
        .await
        .expect("pgvector container started");

    let port = container
        .get_host_port_ipv4(5432)
        .await
        .expect("get mapped port");
    let url = format!("postgres://test:test@127.0.0.1:{port}/test_db");

    let pool = loop {
        match sqlx::PgPool::connect(&url).await {
            Ok(pool) => break pool,
            Err(e) => {
                eprintln!("waiting for pgvector: {e}");
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
    };
    let storage = PostgresStorage::new(pool);
    storage
        .initialize()
        .await
        .expect("storage initialized");

    (container, storage)
}

fn turn(speaker: Uuid, text: &str, at: chrono::DateTime<chrono::Utc>) -> ConversationTurn {
    ConversationTurn {
        speaker_id: speaker,
        session_id: "s".into(),
        role: "user".into(),
        speaker_label: None,
        text: text.into(),
        reasoning: None,
        created_at: at,
    }
}

#[tokio::test]
async fn test_health_check() {
    let (_container, storage) = setup().await;

    let result = storage
        .health_check()
        .await
        .expect("health_check should succeed");
    assert_eq!(result, "ok");
}

/// Speaker ids are opaque UUIDs minted by the voice-identity service — no
/// speakers table exists, so writes for a never-seen id must just work.
#[tokio::test]
async fn test_memories_work_without_speakers_row() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    storage
        .upsert_memory(speaker, "user_name", json!("Alice"), "identity", None, None)
        .await
        .expect("upsert_memory for unseen speaker id should succeed");

    let mem = storage
        .get_memory(speaker, "user_name", None)
        .await
        .expect("get_memory should succeed")
        .expect("memory should exist");
    assert_eq!(mem.content, json!("Alice"));
}

#[tokio::test]
async fn test_turns_work_without_speakers_row() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let turns = vec![turn(speaker, "hello", chrono::Utc::now())];
    storage
        .save_conversation_turns(speaker, "s", &turns, None)
        .await
        .expect("save_conversation_turns for unseen speaker id should succeed");

    let loaded = storage
        .load_conversation_turns(speaker, 10)
        .await
        .expect("load_conversation_turns should succeed");
    assert_eq!(loaded.len(), 1);
}

/// A database created by the previous version has FK constraints from the
/// memory tables to the (now-removed) speakers table. initialize() must drop
/// them so ids minted by the voice-identity service are writable.
#[tokio::test]
async fn test_initialize_drops_legacy_speaker_foreign_keys() {
    let (_container, storage) = setup().await;

    // Recreate the legacy shape: speakers table + FK from speaker_memories.
    sqlx::query(
        "CREATE TABLE speakers (id UUID PRIMARY KEY DEFAULT gen_random_uuid(), name TEXT, role TEXT NOT NULL DEFAULT 'user', created_at TIMESTAMPTZ NOT NULL DEFAULT now())",
    )
    .execute(&storage.pool)
    .await
    .expect("create legacy speakers table");
    for table in ["speaker_memories", "conversation_turns", "speaker_summaries"] {
        sqlx::query(&format!(
            "ALTER TABLE {table} ADD CONSTRAINT {table}_speaker_id_fkey FOREIGN KEY (speaker_id) REFERENCES speakers(id) ON DELETE CASCADE"
        ))
        .execute(&storage.pool)
        .await
        .expect("add legacy FK");
    }

    // With the FK in place, an unseen speaker id must fail...
    let unseen = Uuid::new_v4();
    assert!(
        storage
            .upsert_memory(unseen, "k", json!("v"), "general", None, None)
            .await
            .is_err(),
        "legacy FK should reject unseen speaker ids"
    );

    // ...and after re-initialize (the migration), it must succeed.
    storage.initialize().await.expect("re-initialize");
    storage
        .upsert_memory(unseen, "k", json!("v"), "general", None, None)
        .await
        .expect("post-migration upsert should succeed");
}

#[tokio::test]
async fn test_upsert_get_list_memories() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();

    storage
        .upsert_memory(speaker, "user_name", json!("Alice"), "identity", None, None)
        .await
        .expect("upsert_memory user_name should succeed");
    storage
        .upsert_memory(speaker, "favorite_color", json!("blue"), "preference", None, None)
        .await
        .expect("upsert_memory favorite_color should succeed");

    let mem = storage
        .get_memory(speaker, "user_name", None)
        .await
        .expect("get_memory should succeed")
        .expect("memory should exist");
    assert_eq!(mem.key, "user_name");
    assert_eq!(mem.category, "identity");

    let all = storage
        .list_memories(speaker, None)
        .await
        .expect("list_memories should succeed");
    assert_eq!(all.len(), 2);

    let prefs = storage
        .list_memories_by_category(speaker, "preference", None)
        .await
        .expect("list_memories_by_category should succeed");
    assert_eq!(prefs.len(), 1);
    assert_eq!(prefs[0].key, "favorite_color");

    storage
        .upsert_memory(speaker, "user_name", json!("Bob"), "identity", None, None)
        .await
        .expect("upsert_memory update should succeed");
    let updated = storage
        .get_memory(speaker, "user_name", None)
        .await
        .expect("get_memory should succeed")
        .expect("memory should exist");
    assert_eq!(updated.content, json!("Bob"));
}

#[tokio::test]
async fn test_get_memory_not_found() {
    let (_container, storage) = setup().await;

    let result = storage
        .get_memory(Uuid::new_v4(), "nonexistent", None)
        .await
        .expect("get_memory should succeed");
    assert!(result.is_none());
}

#[tokio::test]
async fn test_save_and_load_conversation_turns() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let now = chrono::Utc::now();
    let turns = vec![
        ConversationTurn {
            speaker_id: speaker,
            session_id: "session-1".into(),
            role: "user".into(),
            speaker_label: Some("Alice".into()),
            text: "hello".into(),
            reasoning: None,
            created_at: now,
        },
        ConversationTurn {
            speaker_id: speaker,
            session_id: "session-1".into(),
            role: "agent".into(),
            speaker_label: None,
            text: "hi there".into(),
            reasoning: Some("user said hello".into()),
            created_at: now + chrono::Duration::milliseconds(1),
        },
    ];

    storage
        .save_conversation_turns(speaker, "session-1", &turns, None)
        .await
        .expect("save_conversation_turns should succeed");

    let loaded = storage
        .load_conversation_turns(speaker, 100)
        .await
        .expect("load_conversation_turns should succeed");
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].text, "hello");
    assert_eq!(loaded[1].text, "hi there");
    assert_eq!(loaded[1].reasoning.as_deref(), Some("user said hello"));
}

#[tokio::test]
async fn test_load_conversation_turns_limit() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let now = chrono::Utc::now();

    for i in 0..5 {
        let turns = vec![turn(
            speaker,
            &format!("msg-{i}"),
            now + chrono::Duration::milliseconds(i64::from(i)),
        )];
        storage
            .save_conversation_turns(speaker, "s", &turns, None)
            .await
            .expect("save_conversation_turns should succeed");
    }

    let loaded = storage
        .load_conversation_turns(speaker, 3)
        .await
        .expect("load_conversation_turns should succeed");
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].text, "msg-2");
    assert_eq!(
        loaded
            .last()
            .expect("loaded should have elements")
            .text,
        "msg-4"
    );
}

#[tokio::test]
async fn test_facts_to_memories_migration() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();

    sqlx::query(
        r"
        CREATE TABLE IF NOT EXISTS speaker_facts (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            speaker_id UUID NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (speaker_id, key)
        )
        ",
    )
    .execute(&storage.pool)
    .await
    .expect("create speaker_facts table should succeed");

    sqlx::query("INSERT INTO speaker_facts (speaker_id, key, value) VALUES ($1, $2, $3)")
        .bind(speaker)
        .bind("some-key")
        .bind("some-value")
        .execute(&storage.pool)
        .await
        .expect("insert into speaker_facts should succeed");

    storage
        .initialize()
        .await
        .expect("re-initialize should trigger migration");

    let mem = storage
        .get_memory(speaker, "some-key", None)
        .await
        .expect("get_memory should succeed")
        .expect("migrated memory should exist");
    assert_eq!(mem.category, "general");
    assert_eq!(mem.content, json!("some-value"));

    let exists = sqlx::query_scalar::<_, bool>(
        "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'speaker_facts')",
    )
    .fetch_one(&storage.pool)
    .await
    .expect("query for table existence should succeed");
    assert!(!exists);
}

#[tokio::test]
async fn test_search_memories_by_embedding() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let emb_food: Vec<f32> = vec![0.1; 768];
    let emb_name: Vec<f32> = vec![0.5; 768];

    storage
        .upsert_memory(
            speaker,
            "food",
            json!("likes pickles"),
            "preference",
            Some(&emb_food),
            None,
        )
        .await
        .expect("upsert_memory food should succeed");
    storage
        .upsert_memory(
            speaker,
            "user_name",
            json!("Alice"),
            "identity",
            Some(&emb_name),
            None,
        )
        .await
        .expect("upsert_memory user_name should succeed");

    let results = storage
        .search_memories(speaker, &emb_food, 5, None)
        .await
        .expect("search_memories should succeed");
    assert!(!results.is_empty());
    assert_eq!(results[0].key, "food");
    assert!(results[0].distance < 1.0);
}

#[tokio::test]
async fn test_search_memories_no_embeddings_returns_empty() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    storage
        .upsert_memory(speaker, "old_fact", json!("no embedding"), "general", None, None)
        .await
        .expect("upsert_memory should succeed");

    let results = storage
        .search_memories(speaker, &vec![0.0; 768], 5, None)
        .await
        .expect("search_memories should succeed");
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_search_turns_by_embedding() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let turns = vec![turn(speaker, "I love pizza", chrono::Utc::now())];
    let embeddings: Vec<Vec<f32>> = vec![vec![0.2; 768]];
    storage
        .save_conversation_turns(speaker, "s", &turns, Some(&embeddings))
        .await
        .expect("save_conversation_turns should succeed");

    let results = storage
        .search_turns(speaker, &vec![0.2; 768], 10)
        .await
        .expect("search_turns should succeed");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text, "I love pizza");
}

#[tokio::test]
async fn test_search_turns_empty_when_no_embeddings() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let turns = vec![turn(speaker, "no embedding turn", chrono::Utc::now())];
    storage
        .save_conversation_turns(speaker, "s", &turns, None)
        .await
        .expect("save_conversation_turns should succeed");

    let results = storage
        .search_turns(speaker, &vec![0.0; 768], 10)
        .await
        .expect("search_turns should succeed");
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_merge_speakers_moves_memories_turns_and_summary() {
    let (_container, storage) = setup().await;

    let target = Uuid::new_v4();
    let source = Uuid::new_v4();

    storage
        .upsert_memory(source, "favorite_color", json!("blue"), "preference", None, None)
        .await
        .expect("upsert_memory on source should succeed");

    let turns = vec![turn(source, "hello from source", chrono::Utc::now())];
    storage
        .save_conversation_turns(source, "s1", &turns, None)
        .await
        .expect("save_conversation_turns should succeed");

    storage
        .upsert_summary(source, "source summary", None)
        .await
        .expect("upsert_summary should succeed");

    storage
        .merge_speakers(source, target)
        .await
        .expect("merge_speakers should succeed");

    let target_memories = storage
        .list_memories(target, None)
        .await
        .expect("list_memories should succeed");
    assert!(target_memories.iter().any(|m| m.key == "favorite_color"));

    let target_turns = storage
        .load_conversation_turns(target, 10)
        .await
        .expect("load_conversation_turns should succeed");
    assert!(target_turns.iter().any(|t| t.text == "hello from source"));

    // Source had a summary and target none: target inherits it.
    let summary = storage
        .get_summary(target)
        .await
        .expect("get_summary should succeed")
        .expect("target should inherit source summary");
    assert_eq!(summary.summary, "source summary");
    assert!(
        storage
            .get_summary(source)
            .await
            .expect("get_summary should succeed")
            .is_none()
    );
}

#[tokio::test]
async fn test_merge_speakers_keeps_target_summary() {
    let (_container, storage) = setup().await;

    let target = Uuid::new_v4();
    let source = Uuid::new_v4();

    storage
        .upsert_summary(source, "source summary", None)
        .await
        .expect("upsert_summary source should succeed");
    storage
        .upsert_summary(target, "target summary", None)
        .await
        .expect("upsert_summary target should succeed");

    storage
        .merge_speakers(source, target)
        .await
        .expect("merge_speakers should succeed");

    let summary = storage
        .get_summary(target)
        .await
        .expect("get_summary should succeed")
        .expect("target summary should remain");
    assert_eq!(summary.summary, "target summary");
    assert!(
        storage
            .get_summary(source)
            .await
            .expect("get_summary should succeed")
            .is_none()
    );
}

#[tokio::test]
async fn test_merge_speakers_last_write_wins() {
    let (_container, storage) = setup().await;

    let target = Uuid::new_v4();
    let source = Uuid::new_v4();

    storage
        .upsert_memory(source, "favorite_food", json!("sushi"), "preference", None, None)
        .await
        .expect("upsert_memory on source should succeed");

    tokio::time::sleep(Duration::from_millis(50)).await;

    storage
        .upsert_memory(target, "favorite_food", json!("pizza"), "preference", None, None)
        .await
        .expect("upsert_memory on target should succeed");

    storage
        .merge_speakers(source, target)
        .await
        .expect("merge_speakers should succeed");

    let mem = storage
        .get_memory(target, "favorite_food", None)
        .await
        .expect("get_memory should succeed")
        .expect("memory should exist");
    assert_eq!(mem.content, json!("pizza"));
}

#[tokio::test]
async fn test_prune_old_turns_by_window() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let speaker2 = Uuid::new_v4();

    let now = chrono::Utc::now();
    let old = now - chrono::Duration::days(60);
    let recent = now - chrono::Duration::days(1);

    for (spk, text, at) in [
        (speaker, "old turn", old),
        (speaker2, "old turn 2", old),
        (speaker, "recent turn", recent),
    ] {
        sqlx::query(
            "INSERT INTO conversation_turns (speaker_id, session_id, role, text, created_at) VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(spk)
        .bind("s")
        .bind("user")
        .bind(text)
        .bind(at)
        .execute(&storage.pool)
        .await
        .expect("insert turn should succeed");
    }

    let pruned = storage
        .prune_old_turns(30)
        .await
        .expect("prune_old_turns should succeed");
    assert_eq!(pruned, 2);

    let loaded = storage
        .load_conversation_turns(speaker, 100)
        .await
        .expect("load_conversation_turns speaker should succeed");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].text, "recent turn");

    let loaded2 = storage
        .load_conversation_turns(speaker2, 100)
        .await
        .expect("load_conversation_turns speaker2 should succeed");
    assert!(loaded2.is_empty());
}

#[tokio::test]
async fn test_upsert_and_get_summary_with_watermark() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let watermark = chrono::Utc::now();
    storage
        .upsert_summary(speaker, "Alice likes pizza", Some(watermark))
        .await
        .expect("upsert_summary should succeed");

    let summary = storage
        .get_summary(speaker)
        .await
        .expect("get_summary should succeed")
        .expect("summary should exist");
    assert_eq!(summary.speaker_id, speaker);
    assert_eq!(summary.summary, "Alice likes pizza");
    assert_eq!(summary.dreamed_up_to, Some(watermark));

    storage
        .upsert_summary(speaker, "Alice likes sushi", Some(watermark))
        .await
        .expect("upsert_summary update should succeed");

    let updated = storage
        .get_summary(speaker)
        .await
        .expect("get_summary should succeed")
        .expect("summary should exist");
    assert_eq!(updated.summary, "Alice likes sushi");
    assert_eq!(updated.dreamed_up_to, Some(watermark));
}

#[tokio::test]
async fn test_list_dreamable_speakers_filters_by_watermark() {
    let (_container, storage) = setup().await;

    let speaker = Uuid::new_v4();
    let now = chrono::Utc::now();
    let old_turn_time = now - chrono::Duration::hours(2);
    let watermark = now - chrono::Duration::hours(1);
    let new_turn_time = now;

    sqlx::query(
        "INSERT INTO conversation_turns (speaker_id, session_id, role, text, created_at) VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(speaker)
    .bind("s")
    .bind("user")
    .bind("old turn")
    .bind(old_turn_time)
    .execute(&storage.pool)
    .await
    .expect("insert old turn should succeed");

    let dreamable = storage
        .list_dreamable_speakers()
        .await
        .expect("list_dreamable_speakers no summary should succeed");
    assert!(dreamable.iter().any(|d| d.speaker_id == speaker));

    storage
        .upsert_summary(speaker, "summary", Some(watermark))
        .await
        .expect("upsert_summary should succeed");

    let dreamable = storage
        .list_dreamable_speakers()
        .await
        .expect("list_dreamable_speakers after watermark should succeed");
    assert!(!dreamable.iter().any(|d| d.speaker_id == speaker));

    sqlx::query(
        "INSERT INTO conversation_turns (speaker_id, session_id, role, text, created_at) VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(speaker)
    .bind("s")
    .bind("user")
    .bind("new turn")
    .bind(new_turn_time)
    .execute(&storage.pool)
    .await
    .expect("insert new turn should succeed");

    let dreamable = storage
        .list_dreamable_speakers()
        .await
        .expect("list_dreamable_speakers after new turn should succeed");
    let entry = dreamable
        .iter()
        .find(|d| d.speaker_id == speaker)
        .expect("speaker should be dreamable after new turn");
    assert_eq!(entry.dreamed_up_to, Some(watermark));
    assert_eq!(entry.summary.as_deref(), Some("summary"));
}
