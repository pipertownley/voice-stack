use serde_json::Value;

use async_trait::async_trait;
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use sqlx::PgPool;
use uuid::Uuid;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("internal error: {0}")]
    Internal(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, StoreError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerMemory {
    pub key: String,
    pub content: Value,
    pub category: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySearchResult {
    pub key: String,
    pub content: Value,
    pub category: String,
    pub distance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub speaker_id: Uuid,
    pub session_id: String,
    pub role: String,
    #[serde(default)]
    pub speaker_label: Option<String>,
    pub text: String,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default = "chrono::Utc::now")]
    pub created_at: chrono::DateTime<chrono::Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSearchResult {
    pub speaker_id: Uuid,
    pub session_id: String,
    pub role: String,
    pub speaker_label: Option<String>,
    pub text: String,
    pub reasoning: Option<String>,
    pub distance: f64,
    pub created_at: chrono::DateTime<chrono::Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, sqlx::FromRow)]
pub struct SpeakerSummary {
    pub speaker_id: Uuid,
    pub summary: String,
    pub dreamed_at: chrono::DateTime<chrono::Utc>,
    pub dreamed_up_to: Option<chrono::DateTime<chrono::Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, sqlx::FromRow)]
pub struct DreamableSpeaker {
    pub speaker_id: Uuid,
    pub summary: Option<String>,
    pub dreamed_up_to: Option<chrono::DateTime<chrono::Utc>>,
}

#[async_trait]
pub trait StorageBackend: Send + Sync {
    async fn initialize(&self) -> Result<()>;
    async fn health_check(&self) -> Result<String>;
    // -- speaker ids are opaque keys minted by the voice-identity service;
    //    the only speaker-level operation here is following a merge.
    async fn merge_speakers(&self, source_id: Uuid, target_id: Uuid) -> Result<()>;
    // -- memories with optional semantic embedding
    async fn upsert_memory(
        &self,
        speaker_id: Uuid,
        key: &str,
        content: Value,
        category: &str,
        embedding: Option<&[f32]>,
        agent_id: Option<String>,
    ) -> Result<()>;
    async fn get_memory(
        &self,
        speaker_id: Uuid,
        key: &str,
        agent_id: Option<String>,
    ) -> Result<Option<SpeakerMemory>>;
    async fn list_memories(
        &self,
        speaker_id: Uuid,
        agent_id: Option<String>,
    ) -> Result<Vec<SpeakerMemory>>;
    async fn list_memories_by_category(
        &self,
        speaker_id: Uuid,
        category: &str,
        agent_id: Option<String>,
    ) -> Result<Vec<SpeakerMemory>>;
    async fn search_memories(
        &self,
        speaker_id: Uuid,
        query_embedding: &[f32],
        limit: i64,
        agent_id: Option<String>,
    ) -> Result<Vec<MemorySearchResult>>;
    // -- conversation turns with optional semantic embedding
    async fn save_conversation_turns(
        &self,
        speaker_id: Uuid,
        session_id: &str,
        turns: &[ConversationTurn],
        embeddings: Option<&[Vec<f32>]>,
    ) -> Result<()>;
    async fn load_conversation_turns(
        &self,
        speaker_id: Uuid,
        limit: i64,
    ) -> Result<Vec<ConversationTurn>>;
    async fn search_turns(
        &self,
        speaker_id: Uuid,
        query_embedding: &[f32],
        limit: i64,
    ) -> Result<Vec<TurnSearchResult>>;
    // -- dreamed summaries
    async fn get_summary(&self, speaker_id: Uuid) -> Result<Option<SpeakerSummary>>;
    async fn upsert_summary(
        &self,
        speaker_id: Uuid,
        summary: &str,
        dreamed_up_to: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<()>;
    async fn load_turns_after(
        &self,
        speaker_id: Uuid,
        after: Option<chrono::DateTime<chrono::Utc>>,
        limit: i64,
    ) -> Result<Vec<ConversationTurn>>;
    async fn prune_old_turns(&self, window_days: u32) -> Result<u64>;
    async fn list_dreamable_speakers(&self) -> Result<Vec<DreamableSpeaker>>;
}

#[derive(Clone)]
pub struct PostgresStorage {
    pub pool: PgPool,
}

impl PostgresStorage {
    #[must_use]
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    async fn migrate_facts_to_memories(&self) -> Result<()> {
        let table_exists = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'speaker_facts')",
        )
        .fetch_one(&self.pool)
        .await?;

        if !table_exists {
            return Ok(());
        }

        let row_count = sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM speaker_facts")
            .fetch_one(&self.pool)
            .await?;

        if row_count == 0 {
            return Ok(());
        }

        tracing::info!("migrating {row_count} speaker_facts to speaker_memories");

        sqlx::query(
            r"
            INSERT INTO speaker_memories (speaker_id, key, content, category)
            SELECT speaker_id, key, to_jsonb(value), 'general'
            FROM speaker_facts
            ON CONFLICT (speaker_id, COALESCE(agent_id, ''), key) DO NOTHING
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query("DROP TABLE IF EXISTS speaker_facts")
            .execute(&self.pool)
            .await?;

        tracing::info!("migrated speaker_facts, dropped old table");
        Ok(())
    }
}

#[derive(sqlx::FromRow)]
struct TurnRow {
    speaker_id: Uuid,
    session_id: String,
    role: String,
    speaker_label: Option<String>,
    text: String,
    reasoning: Option<String>,
    created_at: chrono::DateTime<chrono::Utc>,
}

impl From<TurnRow> for ConversationTurn {
    fn from(r: TurnRow) -> Self {
        Self {
            speaker_id: r.speaker_id,
            session_id: r.session_id,
            role: r.role,
            speaker_label: r.speaker_label,
            text: r.text,
            reasoning: r.reasoning,
            created_at: r.created_at,
        }
    }
}

#[derive(sqlx::FromRow)]
struct MemoryRow {
    key: String,
    content: Value,
    category: String,
}

impl From<MemoryRow> for SpeakerMemory {
    fn from(r: MemoryRow) -> Self {
        Self {
            key: r.key,
            content: r.content,
            category: r.category,
        }
    }
}

#[derive(sqlx::FromRow)]
struct MemorySearchRow {
    key: String,
    content: Value,
    category: String,
    distance: f64,
}

impl From<MemorySearchRow> for MemorySearchResult {
    fn from(r: MemorySearchRow) -> Self {
        Self {
            key: r.key,
            content: r.content,
            category: r.category,
            distance: r.distance,
        }
    }
}

#[derive(sqlx::FromRow)]
struct TurnSearchRow {
    speaker_id: Uuid,
    session_id: String,
    role: String,
    speaker_label: Option<String>,
    text: String,
    reasoning: Option<String>,
    distance: f64,
    created_at: chrono::DateTime<chrono::Utc>,
}

impl From<TurnSearchRow> for TurnSearchResult {
    fn from(r: TurnSearchRow) -> Self {
        Self {
            speaker_id: r.speaker_id,
            session_id: r.session_id,
            role: r.role,
            speaker_label: r.speaker_label,
            text: r.text,
            reasoning: r.reasoning,
            distance: r.distance,
            created_at: r.created_at,
        }
    }
}

impl PostgresStorage {
    // Speaker identity (the speakers table and voice-embedding pools) moved to
    // the voice-identity service; speaker_id columns here are opaque keys. The
    // old FK constraints must go, otherwise writes fail for any speaker id the
    // voice-identity service mints after this deploy.
    async fn drop_speaker_foreign_keys(&self) -> Result<()> {
        for stmt in [
            "ALTER TABLE speaker_memories DROP CONSTRAINT IF EXISTS speaker_memories_speaker_id_fkey",
            "ALTER TABLE conversation_turns DROP CONSTRAINT IF EXISTS conversation_turns_speaker_id_fkey",
            "ALTER TABLE speaker_summaries DROP CONSTRAINT IF EXISTS speaker_summaries_speaker_id_fkey",
        ] {
            sqlx::query(stmt).execute(&self.pool).await?;
        }
        Ok(())
    }

    async fn create_speaker_memories_table(&self) -> Result<()> {
        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS speaker_memories (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                speaker_id UUID NOT NULL,
                key TEXT NOT NULL,
                content JSONB NOT NULL DEFAULT '{}'::jsonb,
                category TEXT NOT NULL DEFAULT 'general',
                agent_id TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(r"ALTER TABLE speaker_memories ADD COLUMN IF NOT EXISTS embedding vector(768)")
            .execute(&self.pool)
            .await?;

        sqlx::query(r"ALTER TABLE speaker_memories ADD COLUMN IF NOT EXISTS agent_id TEXT")
            .execute(&self.pool)
            .await?;

        sqlx::query(r"ALTER TABLE speaker_memories ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now()")
            .execute(&self.pool)
            .await?;

        // Drop the old uniqueness constraint from pre-agent deployments and replace
        // with a scope-aware unique index (shared memories use NULL agent_id).
        sqlx::query(
            r"ALTER TABLE speaker_memories DROP CONSTRAINT IF EXISTS speaker_memories_speaker_id_key_key",
        )
        .execute(&self.pool)
        .await?;
        sqlx::query(
            r"DROP INDEX IF EXISTS speaker_memories_speaker_id_key_key",
        )
        .execute(&self.pool)
        .await?;
        sqlx::query(
            r"CREATE UNIQUE INDEX IF NOT EXISTS idx_speaker_memories_unique
            ON speaker_memories (speaker_id, COALESCE(agent_id, ''), key)",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"CREATE INDEX IF NOT EXISTS idx_speaker_memories_agent
            ON speaker_memories (speaker_id, agent_id)",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"CREATE INDEX IF NOT EXISTS idx_speaker_memories_embedding
            ON speaker_memories USING hnsw (embedding vector_cosine_ops)",
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn create_conversation_turns_table(&self) -> Result<()> {
        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS conversation_turns (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                speaker_id UUID NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                speaker_label TEXT,
                text TEXT NOT NULL,
                reasoning TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"CREATE INDEX IF NOT EXISTS idx_conversation_turns_speaker ON conversation_turns (speaker_id, created_at DESC)",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"ALTER TABLE conversation_turns ADD COLUMN IF NOT EXISTS embedding vector(768)",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"CREATE INDEX IF NOT EXISTS idx_conversation_turns_embedding
            ON conversation_turns USING hnsw (embedding vector_cosine_ops)",
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn create_speaker_summaries_table(&self) -> Result<()> {
        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS speaker_summaries (
                speaker_id UUID PRIMARY KEY,
                summary TEXT NOT NULL,
                dreamed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                dreamed_up_to TIMESTAMPTZ
            )
            ",
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}

#[async_trait]
impl StorageBackend for PostgresStorage {
    async fn initialize(&self) -> Result<()> {
        sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
            .execute(&self.pool)
            .await?;

        self.create_speaker_memories_table().await?;
        self.migrate_facts_to_memories().await?;
        self.create_conversation_turns_table().await?;
        self.create_speaker_summaries_table().await?;
        self.drop_speaker_foreign_keys().await?;

        // The old `speakers` and `voice_embeddings` tables are intentionally
        // NOT dropped here: scripts/seed_voice_speakers.sh reads the named
        // speaker rows into the voice-identity service, then drops both.

        Ok(())
    }

    async fn health_check(&self) -> Result<String> {
        let result = sqlx::query_scalar::<_, String>("SELECT 'ok'")
            .fetch_one(&self.pool)
            .await?;
        Ok(result)
    }

    async fn merge_speakers(&self, source_id: Uuid, target_id: Uuid) -> Result<()> {
        let mut tx = self.pool.begin().await?;

        sqlx::query(
            r"
            DELETE FROM speaker_memories
            WHERE speaker_id = $2
              AND EXISTS (
                SELECT 1 FROM speaker_memories sm2
                WHERE sm2.speaker_id = $1
                  AND sm2.key = speaker_memories.key
                  AND COALESCE(sm2.agent_id, '') = COALESCE(speaker_memories.agent_id, '')
                  AND sm2.updated_at >= speaker_memories.updated_at
              )
            ",
        )
        .bind(source_id)
        .bind(target_id)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            r"
            DELETE FROM speaker_memories
            WHERE speaker_id = $1
              AND EXISTS (
                SELECT 1 FROM speaker_memories sm2
                WHERE sm2.speaker_id = $2
                  AND sm2.key = speaker_memories.key
                  AND COALESCE(sm2.agent_id, '') = COALESCE(speaker_memories.agent_id, '')
                  AND sm2.updated_at > speaker_memories.updated_at
              )
            ",
        )
        .bind(source_id)
        .bind(target_id)
        .execute(&mut *tx)
        .await?;

        sqlx::query("UPDATE speaker_memories SET speaker_id = $2 WHERE speaker_id = $1")
            .bind(source_id)
            .bind(target_id)
            .execute(&mut *tx)
            .await?;

        sqlx::query("UPDATE conversation_turns SET speaker_id = $2 WHERE speaker_id = $1")
            .bind(source_id)
            .bind(target_id)
            .execute(&mut *tx)
            .await?;

        // A speaker has at most one summary row; keep the target's if it has
        // one, otherwise inherit the source's.
        sqlx::query(
            r"
            DELETE FROM speaker_summaries
            WHERE speaker_id = $1
              AND EXISTS (SELECT 1 FROM speaker_summaries WHERE speaker_id = $2)
            ",
        )
        .bind(source_id)
        .bind(target_id)
        .execute(&mut *tx)
        .await?;

        sqlx::query("UPDATE speaker_summaries SET speaker_id = $2 WHERE speaker_id = $1")
            .bind(source_id)
            .bind(target_id)
            .execute(&mut *tx)
            .await?;

        tx.commit().await?;
        Ok(())
    }

    async fn upsert_memory(
        &self,
        speaker_id: Uuid,
        key: &str,
        content: Value,
        category: &str,
        embedding: Option<&[f32]>,
        agent_id: Option<String>,
    ) -> Result<()> {
        let emb = embedding.map(|e| Vector::from(e.to_vec()));
        sqlx::query(
            "INSERT INTO speaker_memories (speaker_id, key, content, category, embedding, agent_id) VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (speaker_id, COALESCE(agent_id, ''), key) DO UPDATE SET content = EXCLUDED.content, category = EXCLUDED.category, embedding = COALESCE(EXCLUDED.embedding, speaker_memories.embedding), updated_at = now()",
        )
        .bind(speaker_id)
        .bind(key)
        .bind(&content)
        .bind(category)
        .bind(&emb)
        .bind(&agent_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn get_memory(
        &self,
        speaker_id: Uuid,
        key: &str,
        agent_id: Option<String>,
    ) -> Result<Option<SpeakerMemory>> {
        let row = sqlx::query_as::<_, MemoryRow>(
            "SELECT key, content, category FROM speaker_memories WHERE speaker_id = $1 AND key = $2 AND (agent_id = $3 OR agent_id IS NULL)",
        )
        .bind(speaker_id)
        .bind(key)
        .bind(&agent_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(Into::into))
    }

    async fn list_memories(
        &self,
        speaker_id: Uuid,
        agent_id: Option<String>,
    ) -> Result<Vec<SpeakerMemory>> {
        let rows = sqlx::query_as::<_, MemoryRow>(
            "SELECT key, content, category FROM speaker_memories WHERE speaker_id = $1 AND (agent_id = $2 OR agent_id IS NULL) ORDER BY key",
        )
        .bind(speaker_id)
        .bind(&agent_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn list_memories_by_category(
        &self,
        speaker_id: Uuid,
        category: &str,
        agent_id: Option<String>,
    ) -> Result<Vec<SpeakerMemory>> {
        let rows = sqlx::query_as::<_, MemoryRow>(
            "SELECT key, content, category FROM speaker_memories WHERE speaker_id = $1 AND category = $2 AND (agent_id = $3 OR agent_id IS NULL) ORDER BY key",
        )
        .bind(speaker_id)
        .bind(category)
        .bind(&agent_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn search_memories(
        &self,
        speaker_id: Uuid,
        query_embedding: &[f32],
        limit: i64,
        agent_id: Option<String>,
    ) -> Result<Vec<MemorySearchResult>> {
        let emb = Vector::from(query_embedding.to_vec());
        let rows = sqlx::query_as::<_, MemorySearchRow>(
            r"
            SELECT key, content, category,
                   embedding <=> $2::vector AS distance
            FROM speaker_memories
            WHERE speaker_id = $1 AND embedding IS NOT NULL AND (agent_id = $4 OR agent_id IS NULL)
            ORDER BY distance
            LIMIT $3
            ",
        )
        .bind(speaker_id)
        .bind(&emb)
        .bind(limit)
        .bind(&agent_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn save_conversation_turns(
        &self,
        speaker_id: Uuid,
        session_id: &str,
        turns: &[ConversationTurn],
        embeddings: Option<&[Vec<f32>]>,
    ) -> Result<()> {
        for (i, turn) in turns.iter().enumerate() {
            let emb: Option<Vector> = embeddings
                .and_then(|embs| embs.get(i))
                .map(|e| Vector::from(e.clone()));
            sqlx::query(
                "INSERT INTO conversation_turns (speaker_id, session_id, role, speaker_label, text, reasoning, embedding, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            )
            .bind(speaker_id)
            .bind(session_id)
            .bind(&turn.role)
            .bind(&turn.speaker_label)
            .bind(&turn.text)
            .bind(&turn.reasoning)
            .bind(&emb)
            .bind(&turn.created_at)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }

    async fn load_conversation_turns(
        &self,
        speaker_id: Uuid,
        limit: i64,
    ) -> Result<Vec<ConversationTurn>> {
        let rows = sqlx::query_as::<_, TurnRow>(
            "SELECT speaker_id, session_id, role, speaker_label, text, reasoning, created_at
             FROM conversation_turns
             WHERE speaker_id = $1
             ORDER BY created_at DESC
             LIMIT $2",
        )
        .bind(speaker_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().rev().map(Into::into).collect())
    }

    async fn search_turns(
        &self,
        speaker_id: Uuid,
        query_embedding: &[f32],
        limit: i64,
    ) -> Result<Vec<TurnSearchResult>> {
        let emb = Vector::from(query_embedding.to_vec());
        let rows = sqlx::query_as::<_, TurnSearchRow>(
            r"
            SELECT speaker_id, session_id, role, speaker_label, text, reasoning, created_at,
                   embedding <=> $2::vector AS distance
            FROM conversation_turns
            WHERE speaker_id = $1 AND embedding IS NOT NULL
            ORDER BY distance
            LIMIT $3
            ",
        )
        .bind(speaker_id)
        .bind(&emb)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn get_summary(&self, speaker_id: Uuid) -> Result<Option<SpeakerSummary>> {
        let row = sqlx::query_as::<_, SpeakerSummary>(
            "SELECT speaker_id, summary, dreamed_at, dreamed_up_to
             FROM speaker_summaries WHERE speaker_id = $1",
        )
        .bind(speaker_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    async fn upsert_summary(
        &self,
        speaker_id: Uuid,
        summary: &str,
        dreamed_up_to: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<()> {
        sqlx::query(
            "INSERT INTO speaker_summaries (speaker_id, summary, dreamed_at, dreamed_up_to)
             VALUES ($1, $2, now(), $3)
             ON CONFLICT (speaker_id) DO UPDATE SET summary = EXCLUDED.summary, dreamed_at = now(), dreamed_up_to = EXCLUDED.dreamed_up_to",
        )
        .bind(speaker_id)
        .bind(summary)
        .bind(dreamed_up_to)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn load_turns_after(
        &self,
        speaker_id: Uuid,
        after: Option<chrono::DateTime<chrono::Utc>>,
        limit: i64,
    ) -> Result<Vec<ConversationTurn>> {
        let rows = sqlx::query_as::<_, TurnRow>(
            "SELECT speaker_id, session_id, role, speaker_label, text, reasoning, created_at
             FROM conversation_turns
             WHERE speaker_id = $1 AND ($2 IS NULL OR created_at > $2)
             ORDER BY created_at ASC
             LIMIT $3",
        )
        .bind(speaker_id)
        .bind(after)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn prune_old_turns(&self, window_days: u32) -> Result<u64> {
        let window_days_i32 = i32::try_from(window_days)
            .map_err(|_| StoreError::Internal(anyhow::anyhow!("window_days too large")))?;
        let result = sqlx::query(
            "DELETE FROM conversation_turns WHERE created_at < now() - ($1 || ' days')::INTERVAL",
        )
        .bind(window_days_i32)
        .execute(&self.pool)
        .await?;
        Ok(result.rows_affected())
    }

    async fn list_dreamable_speakers(&self) -> Result<Vec<DreamableSpeaker>> {
        let rows = sqlx::query_as::<_, DreamableSpeaker>(
            r"
            SELECT DISTINCT ct.speaker_id,
                   ss.summary,
                   ss.dreamed_up_to
            FROM conversation_turns ct
            LEFT JOIN speaker_summaries ss ON ss.speaker_id = ct.speaker_id
            WHERE ss.dreamed_up_to IS NULL OR ct.created_at > ss.dreamed_up_to
            ",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }
}
