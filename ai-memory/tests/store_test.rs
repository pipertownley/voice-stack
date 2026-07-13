use std::time::Duration;

use ai_memory::store::{ConversationTurn, PostgresStorage, StorageBackend};
use serde_json::json;
use testcontainers::{
    ContainerAsync, GenericImage, ImageExt,
    core::{IntoContainerPort, WaitFor},
    runners::AsyncRunner,
};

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

#[tokio::test]
async fn test_upsert_and_get_speaker() {
    let (_container, storage) = setup().await;

    let id = storage
        .upsert_speaker("test-agent", "agent")
        .await
        .expect("upsert_speaker should succeed");
    assert!(!id.is_nil());

    let speaker = storage
        .get_speaker(id)
        .await
        .expect("get_speaker should succeed")
        .expect("speaker should exist");
    assert_eq!(speaker.name.as_deref(), Some("test-agent"));
    assert_eq!(speaker.role, "agent");

    let id2 = storage
        .upsert_speaker("test-agent", "agent")
        .await
        .expect("second upsert_speaker should succeed");
    assert_eq!(id2, id);
}

#[tokio::test]
async fn test_get_speaker_not_found() {
    let (_container, storage) = setup().await;

    let result = storage
        .get_speaker(uuid::Uuid::new_v4())
        .await
        .expect("get_speaker should succeed");
    assert!(result.is_none());
}

#[tokio::test]
async fn test_create_user_speaker() {
    let (_container, storage) = setup().await;

    let id = storage
        .create_user_speaker()
        .await
        .expect("create_user_speaker should succeed");
    assert!(!id.is_nil());

    let speaker = storage
        .get_speaker(id)
        .await
        .expect("get_speaker should succeed")
        .expect("speaker should exist");
    assert!(speaker.name.is_none());
    assert_eq!(speaker.role, "user");
}

#[tokio::test]
async fn test_set_speaker_name() {
    let (_container, storage) = setup().await;

    let id = storage
        .upsert_speaker("old-name", "user")
        .await
        .expect("upsert_speaker should succeed");

    storage
        .set_speaker_name(id, "new-name")
        .await
        .expect("set_speaker_name should succeed");

    let speaker = storage
        .get_speaker(id)
        .await
        .expect("get_speaker should succeed")
        .expect("speaker should exist");
    assert_eq!(speaker.name.as_deref(), Some("new-name"));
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

#[tokio::test]
async fn test_insert_and_search_embeddings() {
    let (_container, storage) = setup().await;

    let speaker_a = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker alice should succeed");
    let speaker_b = storage
        .upsert_speaker("bob", "user")
        .await
        .expect("upsert_speaker bob should succeed");

    let emb_a: Vec<f32> = vec![1.0; 192];
    let emb_b: Vec<f32> = vec![-1.0; 192];

    storage
        .insert_embedding(speaker_a, &emb_a)
        .await
        .expect("insert_embedding for alice should succeed");
    storage
        .insert_embedding(speaker_b, &emb_b)
        .await
        .expect("insert_embedding for bob should succeed");

    let results = storage
        .search_embeddings(&emb_a, 10, None, None)
        .await
        .expect("search_embeddings should succeed");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].speaker_id, speaker_a);
    assert!(results[0].distance < results[1].distance);
    assert_eq!(results[0].speaker_name.as_deref(), Some("alice"));
    assert_eq!(results[0].speaker_role, "user");
}

#[tokio::test]
async fn test_search_embeddings_max_distance_filter() {
    let (_container, storage) = setup().await;

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
    let mut emb: Vec<f32> = vec![0.0; 192];
    emb[0] = 1.0;
    storage
        .insert_embedding(speaker, &emb)
        .await
        .expect("insert_embedding should succeed");

    let mut query: Vec<f32> = vec![0.0; 192];
    query[1] = 1.0;
    let results = storage
        .search_embeddings(&query, 10, Some(0.01), None)
        .await
        .expect("search_embeddings should succeed");
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_purge_old_embeddings() {
    let (_container, storage) = setup().await;

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
    let emb: Vec<f32> = vec![0.5; 192];

    for _ in 0..5 {
        storage
            .insert_embedding(speaker, &emb)
            .await
            .expect("insert_embedding should succeed");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let purged = storage
        .purge_old_embeddings(2, 0)
        .await
        .expect("purge_old_embeddings should succeed");
    assert!(purged > 0);

    let results = storage
        .search_embeddings(&emb, 10, None, None)
        .await
        .expect("search_embeddings should succeed");
    assert_eq!(results.len(), 2);
}

#[tokio::test]
async fn test_upsert_get_list_memories() {
    let (_container, storage) = setup().await;

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

    let result = storage
        .get_memory(speaker, "nonexistent", None)
        .await
        .expect("get_memory should succeed");
    assert!(result.is_none());
}

#[tokio::test]
async fn test_save_and_load_conversation_turns() {
    let (_container, storage) = setup().await;

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
    let now = chrono::Utc::now();

    for i in 0..5 {
        let turns = vec![ConversationTurn {
            speaker_id: speaker,
            session_id: "s".into(),
            role: "user".into(),
            speaker_label: None,
            text: format!("msg-{i}"),
            reasoning: None,
            created_at: now + chrono::Duration::milliseconds(i as i64),
        }];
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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
    let now = chrono::Utc::now();

    let turns = vec![ConversationTurn {
        speaker_id: speaker,
        session_id: "s".into(),
        role: "user".into(),
        speaker_label: None,
        text: "I love pizza".into(),
        reasoning: None,
        created_at: now,
    }];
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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");
    let now = chrono::Utc::now();

    let turns = vec![ConversationTurn {
        speaker_id: speaker,
        session_id: "s".into(),
        role: "user".into(),
        speaker_label: None,
        text: "no embedding turn".into(),
        reasoning: None,
        created_at: now,
    }];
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
async fn test_merge_speakers() {
    let (_container, storage) = setup().await;

    let target = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker alice should succeed");
    let source = storage
        .create_user_speaker()
        .await
        .expect("create_user_speaker should succeed");

    let emb: Vec<f32> = vec![1.0; 192];
    storage
        .insert_embedding(source, &emb)
        .await
        .expect("insert_embedding source should succeed");

    storage
        .upsert_memory(source, "favorite_color", json!("blue"), "preference", None, None)
        .await
        .expect("upsert_memory on source should succeed");

    let now = chrono::Utc::now();
    let turns = vec![ConversationTurn {
        speaker_id: source,
        session_id: "s1".into(),
        role: "user".into(),
        speaker_label: None,
        text: "hello from source".into(),
        reasoning: None,
        created_at: now,
    }];
    storage
        .save_conversation_turns(source, "s1", &turns, None)
        .await
        .expect("save_conversation_turns should succeed");

    storage
        .merge_speakers(source, target)
        .await
        .expect("merge_speakers should succeed");

    let target_embeddings = storage
        .search_embeddings(&emb, 10, None, None)
        .await
        .expect("search_embeddings should succeed");
    assert!(target_embeddings.iter().any(|e| e.speaker_id == target));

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

    let source_speaker = storage
        .get_speaker(source)
        .await
        .expect("get_speaker should succeed");
    assert!(source_speaker.is_some());
    assert!(source_speaker.unwrap().name.is_none());
}

#[tokio::test]
async fn test_merge_speakers_last_write_wins() {
    let (_container, storage) = setup().await;

    let target = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker alice should succeed");
    let source = storage
        .create_user_speaker()
        .await
        .expect("create_user_speaker should succeed");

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
async fn test_find_speaker_by_name() {
    let (_container, storage) = setup().await;

    let id = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

    let found = storage
        .find_speaker_by_name("alice", "user")
        .await
        .expect("find_speaker_by_name should succeed");
    assert_eq!(found, Some(id));

    let not_found = storage
        .find_speaker_by_name("bob", "user")
        .await
        .expect("find_speaker_by_name should succeed");
    assert_eq!(not_found, None);
}

#[tokio::test]
async fn test_search_embeddings_role_filter() {
    let (_container, storage) = setup().await;

    let user_speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker alice should succeed");
    let agent_speaker = storage
        .upsert_speaker("agent-bot", "agent")
        .await
        .expect("upsert_speaker agent should succeed");

    let emb: Vec<f32> = vec![1.0; 192];
    storage
        .insert_embedding(user_speaker, &emb)
        .await
        .expect("insert_embedding user should succeed");
    storage
        .insert_embedding(agent_speaker, &emb)
        .await
        .expect("insert_embedding agent should succeed");

    let all_results = storage
        .search_embeddings(&emb, 10, None, None)
        .await
        .expect("search_embeddings without role should succeed");
    assert_eq!(all_results.len(), 2);

    let user_results = storage
        .search_embeddings(&emb, 10, None, Some("user"))
        .await
        .expect("search_embeddings with role=user should succeed");
    assert_eq!(user_results.len(), 1);
    assert_eq!(user_results[0].speaker_id, user_speaker);
    assert_eq!(user_results[0].speaker_role, "user");

    let agent_results = storage
        .search_embeddings(&emb, 10, None, Some("agent"))
        .await
        .expect("search_embeddings with role=agent should succeed");
    assert_eq!(agent_results.len(), 1);
    assert_eq!(agent_results[0].speaker_id, agent_speaker);
    assert_eq!(agent_results[0].speaker_role, "agent");
}

#[tokio::test]
async fn test_prune_old_turns_by_window() {
    let (_container, storage) = setup().await;

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker alice should succeed");
    let speaker2 = storage
        .upsert_speaker("bob", "user")
        .await
        .expect("upsert_speaker bob should succeed");

    let now = chrono::Utc::now();
    let old = now - chrono::Duration::days(60);
    let recent = now - chrono::Duration::days(1);

    sqlx::query(
        "INSERT INTO conversation_turns (speaker_id, session_id, role, text, created_at) VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(speaker)
    .bind("s")
    .bind("user")
    .bind("old turn")
    .bind(old)
    .execute(&storage.pool)
    .await
    .expect("insert old turn should succeed");

    sqlx::query(
        "INSERT INTO conversation_turns (speaker_id, session_id, role, text, created_at) VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(speaker2)
    .bind("s")
    .bind("user")
    .bind("old turn 2")
    .bind(old)
    .execute(&storage.pool)
    .await
    .expect("insert old turn 2 should succeed");

    sqlx::query(
        "INSERT INTO conversation_turns (speaker_id, session_id, role, text, created_at) VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(speaker)
    .bind("s")
    .bind("user")
    .bind("recent turn")
    .bind(recent)
    .execute(&storage.pool)
    .await
    .expect("insert recent turn should succeed");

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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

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

    let speaker = storage
        .upsert_speaker("alice", "user")
        .await
        .expect("upsert_speaker should succeed");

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
