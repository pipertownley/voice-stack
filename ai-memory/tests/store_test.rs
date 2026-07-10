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

    let port = container.get_host_port_ipv4(5432).await.unwrap();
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
    storage.initialize().await.expect("storage initialized");

    (container, storage)
}

#[tokio::test]
async fn test_upsert_and_get_speaker() {
    let (_container, storage) = setup().await;

    let id = storage.upsert_speaker("test-agent", "agent").await.unwrap();
    assert!(!id.is_nil());

    let speaker = storage.get_speaker(id).await.unwrap().unwrap();
    assert_eq!(speaker.name.as_deref(), Some("test-agent"));
    assert_eq!(speaker.role, "agent");

    // Upsert same name + role deduplicates
    let id2 = storage.upsert_speaker("test-agent", "agent").await.unwrap();
    assert_eq!(id2, id);
}

#[tokio::test]
async fn test_get_speaker_not_found() {
    let (_container, storage) = setup().await;

    let result = storage.get_speaker(uuid::Uuid::new_v4()).await.unwrap();
    assert!(result.is_none());
}

#[tokio::test]
async fn test_create_user_speaker() {
    let (_container, storage) = setup().await;

    let id = storage.create_user_speaker().await.unwrap();
    assert!(!id.is_nil());

    let speaker = storage.get_speaker(id).await.unwrap().unwrap();
    assert!(speaker.name.is_none());
    assert_eq!(speaker.role, "user");
}

#[tokio::test]
async fn test_set_speaker_name() {
    let (_container, storage) = setup().await;

    let id = storage.upsert_speaker("old-name", "user").await.unwrap();

    storage.set_speaker_name(id, "new-name").await.unwrap();

    let speaker = storage.get_speaker(id).await.unwrap().unwrap();
    assert_eq!(speaker.name.as_deref(), Some("new-name"));
}

#[tokio::test]
async fn test_health_check() {
    let (_container, storage) = setup().await;

    let result = storage.health_check().await.unwrap();
    assert_eq!(result, "ok");
}

#[tokio::test]
async fn test_insert_and_search_embeddings() {
    let (_container, storage) = setup().await;

    let speaker_a = storage.upsert_speaker("alice", "user").await.unwrap();
    let speaker_b = storage.upsert_speaker("bob", "user").await.unwrap();

    // Orthogonal embeddings
    let emb_a: Vec<f32> = vec![1.0; 256];
    let emb_b: Vec<f32> = vec![-1.0; 256];

    storage.insert_embedding(speaker_a, &emb_a).await.unwrap();
    storage.insert_embedding(speaker_b, &emb_b).await.unwrap();

    // Search with emb_a — should match alice first
    let results = storage.search_embeddings(&emb_a, 10, None).await.unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].speaker_id, speaker_a);
    assert!(results[0].distance < results[1].distance);
    assert_eq!(results[0].speaker_name.as_deref(), Some("alice"));
    assert_eq!(results[0].speaker_role, "user");
}

#[tokio::test]
async fn test_search_embeddings_max_distance_filter() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
    let mut emb: Vec<f32> = vec![0.0; 256];
    emb[0] = 1.0;
    storage.insert_embedding(speaker, &emb).await.unwrap();

    // Orthogonal vector — cosine distance ~1.0
    let mut query: Vec<f32> = vec![0.0; 256];
    query[1] = 1.0;
    let results = storage
        .search_embeddings(&query, 10, Some(0.01))
        .await
        .unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_purge_old_embeddings() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
    let emb: Vec<f32> = vec![0.5; 256];

    // Insert 5 embeddings
    for _ in 0..5 {
        storage.insert_embedding(speaker, &emb).await.unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Purge with window=0 days (should drop all but the newest 2)
    let purged = storage.purge_old_embeddings(2, 0).await.unwrap();
    assert!(purged > 0);

    let results = storage.search_embeddings(&emb, 10, None).await.unwrap();
    assert_eq!(results.len(), 2);
}

#[tokio::test]
async fn test_upsert_get_list_memories() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();

    storage
        .upsert_memory(speaker, "user_name", json!("Alice"), "identity", None)
        .await
        .unwrap();
    storage
        .upsert_memory(speaker, "favorite_color", json!("blue"), "preference", None)
        .await
        .unwrap();

    // Get single
    let mem = storage
        .get_memory(speaker, "user_name")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(mem.key, "user_name");
    assert_eq!(mem.category, "identity");

    // List all
    let all = storage.list_memories(speaker).await.unwrap();
    assert_eq!(all.len(), 2);

    // List by category
    let prefs = storage
        .list_memories_by_category(speaker, "preference")
        .await
        .unwrap();
    assert_eq!(prefs.len(), 1);
    assert_eq!(prefs[0].key, "favorite_color");

    // Upsert updates
    storage
        .upsert_memory(speaker, "user_name", json!("Bob"), "identity", None)
        .await
        .unwrap();
    let updated = storage
        .get_memory(speaker, "user_name")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(updated.content, json!("Bob"));
}

#[tokio::test]
async fn test_get_memory_not_found() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();

    let result = storage.get_memory(speaker, "nonexistent").await.unwrap();
    assert!(result.is_none());
}

#[tokio::test]
async fn test_save_and_load_conversation_turns() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();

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
            created_at: now,
        },
    ];

    storage
        .save_conversation_turns(speaker, "session-1", &turns, None)
        .await
        .unwrap();

    let loaded = storage.load_conversation_turns(speaker, 100).await.unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].text, "hello");
    assert_eq!(loaded[1].text, "hi there");
    assert_eq!(loaded[1].reasoning.as_deref(), Some("user said hello"));
}

#[tokio::test]
async fn test_load_conversation_turns_limit() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
    let now = chrono::Utc::now();

    for i in 0..5 {
        let turns = vec![ConversationTurn {
            speaker_id: speaker,
            session_id: "s".into(),
            role: "user".into(),
            speaker_label: None,
            text: format!("msg-{i}"),
            reasoning: None,
            created_at: now,
        }];
        storage
            .save_conversation_turns(speaker, "s", &turns, None)
            .await
            .unwrap();
    }

    let loaded = storage.load_conversation_turns(speaker, 3).await.unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].text, "msg-2");
    assert_eq!(loaded.last().unwrap().text, "msg-4");
}

#[tokio::test]
async fn test_facts_to_memories_migration() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();

    // Create the legacy speaker_facts table directly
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
    .execute(storage.pool())
    .await
    .unwrap();

    sqlx::query("INSERT INTO speaker_facts (speaker_id, key, value) VALUES ($1, $2, $3)")
        .bind(speaker)
        .bind("some-key")
        .bind("some-value")
        .execute(storage.pool())
        .await
        .unwrap();

    // Re-initialize to trigger migration
    storage.initialize().await.unwrap();

    let mem = storage
        .get_memory(speaker, "some-key")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(mem.category, "general");
    assert_eq!(mem.content, json!("some-value"));

    // Verify old table is dropped
    let exists = sqlx::query_scalar::<_, bool>(
        "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'speaker_facts')",
    )
    .fetch_one(storage.pool())
    .await
    .unwrap();
    assert!(!exists);
}

#[tokio::test]
async fn test_search_memories_by_embedding() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
    let emb_food: Vec<f32> = vec![0.1; 768];
    let emb_name: Vec<f32> = vec![0.5; 768];

    storage
        .upsert_memory(
            speaker,
            "food",
            json!("likes pickles"),
            "preference",
            Some(&emb_food),
        )
        .await
        .unwrap();
    storage
        .upsert_memory(
            speaker,
            "user_name",
            json!("Alice"),
            "identity",
            Some(&emb_name),
        )
        .await
        .unwrap();

    // Search with embedding similar to food
    let results = storage
        .search_memories(speaker, &emb_food, 5)
        .await
        .unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].key, "food");
    assert!(results[0].distance < 1.0);
}

#[tokio::test]
async fn test_search_memories_no_embeddings_returns_empty() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
    storage
        .upsert_memory(speaker, "old_fact", json!("no embedding"), "general", None)
        .await
        .unwrap();

    let results = storage
        .search_memories(speaker, &vec![0.0; 768], 5)
        .await
        .unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_search_turns_by_embedding() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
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
        .unwrap();

    let results = storage
        .search_turns(speaker, &vec![0.2; 768], 10)
        .await
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text, "I love pizza");
}

#[tokio::test]
async fn test_search_turns_empty_when_no_embeddings() {
    let (_container, storage) = setup().await;

    let speaker = storage.upsert_speaker("alice", "user").await.unwrap();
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
        .unwrap();

    let results = storage
        .search_turns(speaker, &vec![0.0; 768], 10)
        .await
        .unwrap();
    assert!(results.is_empty());
}
