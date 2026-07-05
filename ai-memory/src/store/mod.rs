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
pub struct SpeakerFact {
    pub key: String,
    pub value: String,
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
    pub created_at: chrono::DateTime<chrono::Utc>,
}

#[async_trait]
pub trait StorageBackend: Send + Sync {
    async fn initialize(&self) -> Result<()>;
    async fn health_check(&self) -> Result<String>;
    // -- speaker API
    async fn upsert_speaker(&self, name: &str, role: &str) -> Result<Uuid>;
    async fn create_user_speaker(&self) -> Result<Uuid>;
    async fn set_speaker_name(&self, speaker_id: Uuid, name: &str) -> Result<()>;
    async fn get_speaker(&self, speaker_id: Uuid) -> Result<Option<SpeakerInfo>>;
    async fn insert_embedding(&self, speaker_id: Uuid, embedding: &[f32]) -> Result<()>;
    async fn search_embeddings(&self, embedding: &[f32], limit: i64, max_distance: Option<f64>) -> Result<Vec<VoiceEmbeddingSearch>>;
    async fn purge_old_embeddings(&self, min_per_speaker: usize, window_days: u32) -> Result<usize>;
    async fn upsert_fact(&self, speaker_id: Uuid, key: &str, value: &str) -> Result<()>;
    async fn get_fact(&self, speaker_id: Uuid, key: &str) -> Result<Option<String>>;
    async fn list_facts(&self, speaker_id: Uuid) -> Result<Vec<SpeakerFact>>;
    // -- conversation turns
    async fn save_conversation_turns(&self, speaker_id: Uuid, session_id: &str, turns: &[ConversationTurn]) -> Result<()>;
    async fn load_conversation_turns(&self, speaker_id: Uuid, limit: i64) -> Result<Vec<ConversationTurn>>;
}

#[derive(Clone)]
pub struct PostgresStorage {
    pool: PgPool,
}

impl PostgresStorage {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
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
        Self { id: r.id, name: r.name, role: r.role, created_at: r.created_at }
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
struct FactRow {
    key: String,
    value: String,
}

impl From<FactRow> for SpeakerFact {
    fn from(r: FactRow) -> Self {
        Self { key: r.key, value: r.value }
    }
}

#[async_trait]
impl StorageBackend for PostgresStorage {
    async fn initialize(&self) -> Result<()> {
        sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
            .execute(&self.pool)
            .await?;

        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS speakers (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                name TEXT,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE NULLS NOT DISTINCT (name, role)
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS voice_embeddings (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                speaker_id UUID NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                embedding vector(256) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE INDEX IF NOT EXISTS idx_voice_embeddings_speaker
            ON voice_embeddings (speaker_id)
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"
            CREATE TABLE IF NOT EXISTS speaker_facts (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                speaker_id UUID NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (speaker_id, key)
            )
            ",
        )
        .execute(&self.pool)
        .await?;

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
             ON CONFLICT (name, role) DO UPDATE SET name = EXCLUDED.name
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
        sqlx::query("UPDATE speakers SET name = $1 WHERE id = $2")
            .bind(name)
            .bind(speaker_id)
            .execute(&self.pool)
            .await?;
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
        sqlx::query(
            "INSERT INTO voice_embeddings (speaker_id, embedding) VALUES ($1, $2)",
        )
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
            ORDER BY distance
            LIMIT $2
            ",
        )
        .bind(&emb)
        .bind(limit)
        .bind(max_distance)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn purge_old_embeddings(&self, min_per_speaker: usize, window_days: u32) -> Result<usize> {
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
        .bind(min_per_speaker as i64)
        .bind(window_days as i32)
        .execute(&self.pool)
        .await?;
        Ok(result.rows_affected() as usize)
    }

    async fn upsert_fact(&self, speaker_id: Uuid, key: &str, value: &str) -> Result<()> {
        sqlx::query(
            "INSERT INTO speaker_facts (speaker_id, key, value) VALUES ($1, $2, $3)
             ON CONFLICT (speaker_id, key) DO UPDATE SET value = EXCLUDED.value",
        )
        .bind(speaker_id)
        .bind(key)
        .bind(value)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn get_fact(&self, speaker_id: Uuid, key: &str) -> Result<Option<String>> {
        let row = sqlx::query_scalar::<_, String>(
            "SELECT value FROM speaker_facts WHERE speaker_id = $1 AND key = $2",
        )
        .bind(speaker_id)
        .bind(key)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    async fn list_facts(&self, speaker_id: Uuid) -> Result<Vec<SpeakerFact>> {
        let rows = sqlx::query_as::<_, FactRow>(
            "SELECT key, value FROM speaker_facts WHERE speaker_id = $1 ORDER BY key",
        )
        .bind(speaker_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn save_conversation_turns(&self, speaker_id: Uuid, session_id: &str, turns: &[ConversationTurn]) -> Result<()> {
        for turn in turns {
            sqlx::query(
                "INSERT INTO conversation_turns (speaker_id, session_id, role, speaker_label, text, reasoning)
                 VALUES ($1, $2, $3, $4, $5, $6)",
            )
            .bind(speaker_id)
            .bind(session_id)
            .bind(&turn.role)
            .bind(&turn.speaker_label)
            .bind(&turn.text)
            .bind(&turn.reasoning)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }

    async fn load_conversation_turns(&self, speaker_id: Uuid, limit: i64) -> Result<Vec<ConversationTurn>> {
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
}
