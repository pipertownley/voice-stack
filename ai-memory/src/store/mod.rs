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
pub struct SpeakerInfo {
    pub id: Uuid,
    pub name: Option<String>,
    pub role: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
}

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
pub struct VoiceEmbeddingSearch {
    pub speaker_id: Uuid,
    pub embedding_id: Uuid,
    pub speaker_name: Option<String>,
    pub speaker_role: String,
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
    // -- speaker API
    async fn upsert_speaker(&self, name: &str, role: &str) -> Result<Uuid>;
    async fn create_user_speaker(&self) -> Result<Uuid>;
    async fn set_speaker_name(&self, speaker_id: Uuid, name: &str) -> Result<()>;
    async fn merge_speakers(&self, source_id: Uuid, target_id: Uuid) -> Result<()>;
    async fn find_speaker_by_name(&self, name: &str, role: &str) -> Result<Option<Uuid>>;
    async fn get_speaker(&self, speaker_id: Uuid) -> Result<Option<SpeakerInfo>>;
    async fn insert_embedding(&self, speaker_id: Uuid, embedding: &[f32]) -> Result<()>;
    async fn search_embeddings(
        &self,
        embedding: &[f32],
        limit: i64,
        max_distance: Option<f64>,
        role: Option<&str>,
    ) -> Result<Vec<VoiceEmbeddingSearch>>;
    async fn purge_old_embeddings(&self, min_per_speaker: usize, window_days: u32)
    -> Result<usize>;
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
struct SpeakerRow {
    id: Uuid,
    name: Option<String>,
    role: String,
    created_at: chrono::DateTime<chrono::Utc>,
}

impl From<SpeakerRow> for SpeakerInfo {
    fn from(r: SpeakerRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            role: r.role,
            created_at: r.created_at,
        }
    }
}

#[derive(sqlx::FromRow)]
struct EmbeddingSearchRow {
    speaker_id: Uuid,
    embedding_id: Uuid,
    speaker_name: Option<String>,
    speaker_role: String,
    distance: f64,
}

impl From<EmbeddingSearchRow> for VoiceEmbeddingSearch {
    fn from(r: EmbeddingSearchRow) -> Self {
        Self {
            speaker_id: r.speaker_id,
            embedding_id: r.embedding_id,
            speaker_name: r.speaker_name,
            speaker_role: r.speaker_role,
            distance: r.distance,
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
    async fn create_speakers_table(&self) -> Result<()> {
        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS speakers (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                name TEXT,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        // Anonymous speakers must not collapse into a single row; only named
        // speakers need uniqueness. Drop the old NULLS NOT DISTINCT constraint
        // if it exists from previous deployments.
        sqlx::query(r"ALTER TABLE speakers DROP CONSTRAINT IF EXISTS speakers_name_role_key")
            .execute(&self.pool)
            .await?;
        sqlx::query(
            r"CREATE UNIQUE INDEX IF NOT EXISTS idx_speakers_named_role ON speakers (name, role) WHERE name IS NOT NULL",
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn create_voice_embeddings_table(&self) -> Result<()> {
        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS voice_embeddings (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                speaker_id UUID NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                embedding vector(192) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"
            CREATE INDEX IF NOT EXISTS idx_voice_embeddings_speaker
            ON voice_embeddings (speaker_id)
            ",
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // Voice embeddings switched models (homemade CNN -> NVIDIA TitaNet), which changed
    // the embedding dimension from 256 to 192. Old embeddings are from an incompatible
    // vector space, so on the one deploy where the column is still the old width, wipe
    // the pool and widen/narrow the column. No-op once the column already matches, and
    // no-op on a fresh DB (create_voice_embeddings_table creates it at 192 directly).
    async fn migrate_voice_embedding_dim(&self, target_dim: i32) -> Result<()> {
        let table_exists: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'voice_embeddings')",
        )
        .fetch_one(&self.pool)
        .await?;

        if !table_exists {
            return Ok(());
        }

        let current_dim: Option<i32> = sqlx::query_scalar(
            "SELECT atttypmod FROM pg_attribute
             WHERE attrelid = 'voice_embeddings'::regclass AND attname = 'embedding'",
        )
        .fetch_optional(&self.pool)
        .await?;

        if current_dim == Some(target_dim) {
            return Ok(());
        }

        tracing::info!(
            "migrating voice_embeddings.embedding from {:?} to vector({target_dim}) dims (model change); discarding existing embeddings",
            current_dim
        );

        sqlx::query("TRUNCATE TABLE voice_embeddings")
            .execute(&self.pool)
            .await?;
        sqlx::query(&format!(
            "ALTER TABLE voice_embeddings ALTER COLUMN embedding TYPE vector({target_dim})"
        ))
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    async fn create_speaker_memories_table(&self) -> Result<()> {
        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS speaker_memories (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                speaker_id UUID NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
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
                speaker_id UUID NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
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
                speaker_id UUID PRIMARY KEY REFERENCES speakers(id) ON DELETE CASCADE,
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

        self.create_speakers_table().await?;
        self.migrate_voice_embedding_dim(192).await?;
        self.create_voice_embeddings_table().await?;
        self.create_speaker_memories_table().await?;
        self.migrate_facts_to_memories().await?;
        self.create_conversation_turns_table().await?;
        self.create_speaker_summaries_table().await?;

        Ok(())
    }

    async fn health_check(&self) -> Result<String> {
        let result = sqlx::query_scalar::<_, String>("SELECT 'ok'")
            .fetch_one(&self.pool)
            .await?;
        Ok(result)
    }

    async fn upsert_speaker(&self, name: &str, role: &str) -> Result<Uuid> {
        let row = sqlx::query_scalar::<_, Uuid>(
            "INSERT INTO speakers (name, role) VALUES ($1, $2)
             ON CONFLICT (name, role) WHERE name IS NOT NULL
             DO UPDATE SET name = EXCLUDED.name
             RETURNING id",
        )
        .bind(name)
        .bind(role)
        .fetch_one(&self.pool)
        .await?;
        Ok(row)
    }

    async fn create_user_speaker(&self) -> Result<Uuid> {
        let row = sqlx::query_scalar::<_, Uuid>(
            "INSERT INTO speakers (name, role) VALUES (NULL, 'user') RETURNING id",
        )
        .fetch_one(&self.pool)
        .await?;
        Ok(row)
    }

    async fn set_speaker_name(&self, speaker_id: Uuid, name: &str) -> Result<()> {
        let normalized = if name.trim().is_empty() {
            None
        } else {
            Some(name.trim())
        };
        sqlx::query("UPDATE speakers SET name = $1 WHERE id = $2")
            .bind(normalized)
            .bind(speaker_id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn find_speaker_by_name(&self, name: &str, role: &str) -> Result<Option<Uuid>> {
        let row = sqlx::query_scalar::<_, Uuid>(
            "SELECT id FROM speakers WHERE name = $1 AND role = $2 LIMIT 1",
        )
        .bind(name)
        .bind(role)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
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

        sqlx::query("UPDATE voice_embeddings SET speaker_id = $2 WHERE speaker_id = $1")
            .bind(source_id)
            .bind(target_id)
            .execute(&mut *tx)
            .await?;

        sqlx::query("UPDATE conversation_turns SET speaker_id = $2 WHERE speaker_id = $1")
            .bind(source_id)
            .bind(target_id)
            .execute(&mut *tx)
            .await?;

        sqlx::query("UPDATE speakers SET name = NULL WHERE id = $1")
            .bind(source_id)
            .execute(&mut *tx)
            .await?;

        tx.commit().await?;
        Ok(())
    }

    async fn get_speaker(&self, speaker_id: Uuid) -> Result<Option<SpeakerInfo>> {
        let row = sqlx::query_as::<_, SpeakerRow>(
            "SELECT id, name, role, created_at FROM speakers WHERE id = $1",
        )
        .bind(speaker_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(Into::into))
    }

    async fn insert_embedding(&self, speaker_id: Uuid, embedding: &[f32]) -> Result<()> {
        let emb = Vector::from(embedding.to_vec());
        sqlx::query("INSERT INTO voice_embeddings (speaker_id, embedding) VALUES ($1, $2)")
            .bind(speaker_id)
            .bind(&emb)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    async fn search_embeddings(
        &self,
        embedding: &[f32],
        limit: i64,
        max_distance: Option<f64>,
        role: Option<&str>,
    ) -> Result<Vec<VoiceEmbeddingSearch>> {
        let emb = Vector::from(embedding.to_vec());
        let rows = sqlx::query_as::<_, EmbeddingSearchRow>(
            r"
            SELECT s.id AS speaker_id, ve.id AS embedding_id,
                   s.name AS speaker_name, s.role AS speaker_role,
                   ve.embedding <=> $1::vector AS distance
            FROM voice_embeddings ve
            JOIN speakers s ON s.id = ve.speaker_id
            WHERE ($3 IS NULL OR ve.embedding <=> $1::vector < $3)
              AND ($4 IS NULL OR s.role = $4)
            ORDER BY distance
            LIMIT $2
            ",
        )
        .bind(&emb)
        .bind(limit)
        .bind(max_distance)
        .bind(role)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn purge_old_embeddings(
        &self,
        min_per_speaker: usize,
        window_days: u32,
    ) -> Result<usize> {
        let min_per_speaker_i64 = i64::try_from(min_per_speaker)
            .map_err(|_| StoreError::Internal(anyhow::anyhow!("min_per_speaker too large")))?;
        let window_days_i32 = i32::try_from(window_days)
            .map_err(|_| StoreError::Internal(anyhow::anyhow!("window_days too large")))?;
        let result = sqlx::query(
            r"
            DELETE FROM voice_embeddings
            WHERE id IN (
                SELECT id FROM (
                    SELECT id,
                           ROW_NUMBER() OVER (PARTITION BY speaker_id ORDER BY created_at DESC) AS rn,
                           created_at
                    FROM voice_embeddings
                ) sub
                WHERE sub.rn > $1
                  AND sub.created_at < now() - ($2 || ' days')::INTERVAL
            )
            ",
        )
        .bind(min_per_speaker_i64)
        .bind(window_days_i32)
        .execute(&self.pool)
        .await?;
        let rows = usize::try_from(result.rows_affected())
            .map_err(|_| StoreError::Internal(anyhow::anyhow!("rows affected exceeds usize")))?;
        Ok(rows)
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
