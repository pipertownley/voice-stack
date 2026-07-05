use async_trait::async_trait;
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::PgPool;
use uuid::Uuid;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("store '{0}' already exists")]
    AlreadyExists(String),
    #[error("store '{0}' not found")]
    NotFound(String),
    #[error("store '{0}' does not have embeddings enabled")]
    EmbeddingsNotEnabled(String),
    #[error("invalid field name: '{0}'")]
    InvalidFieldName(String),
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("internal error: {0}")]
    Internal(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, StoreError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreRecord {
    pub id: Uuid,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
    pub data: Value,
    pub embedding: Option<Vector>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: Uuid,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
    pub data: Value,
    pub embedding: Option<Vector>,
    pub distance: f64,
}

#[derive(Debug, Clone)]
pub struct StoreConfig {
    pub embedding_dimensions: Option<u32>,
    pub indexed_fields: Vec<String>,
}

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
    // -- legacy dynamic store API (voice_profiles, agent_facts)
    async fn create_store(&self, agent_id: &str, name: &str, config: StoreConfig) -> Result<()>;
    async fn list_stores(&self, agent_id: &str) -> Result<Vec<String>>;
    async fn get_store_config(&self, agent_id: &str, name: &str) -> Result<StoreConfig>;
    async fn drop_store(&self, agent_id: &str, name: &str) -> Result<()>;
    async fn health_check(&self) -> Result<String>;
    async fn insert_item(&self, agent_id: &str, store: &str, data: Value, embedding: Option<Vector>) -> Result<StoreRecord>;
    async fn query_items(&self, agent_id: &str, store: &str, filters: &[(&str, &str)]) -> Result<Vec<StoreRecord>>;
    async fn get_item(&self, agent_id: &str, store: &str, id: Uuid) -> Result<Option<StoreRecord>>;
    async fn update_item(&self, agent_id: &str, store: &str, id: Uuid, data: Value, embedding: Option<Vector>) -> Result<Option<StoreRecord>>;
    async fn delete_item(&self, agent_id: &str, store: &str, id: Uuid) -> Result<bool>;
    async fn search_items(&self, agent_id: &str, store: &str, embedding: &Vector, limit: i64, max_distance: Option<f64>) -> Result<Vec<SearchResult>>;
    async fn batch_insert_items(&self, agent_id: &str, store: &str, items: Vec<(Value, Option<Vector>)>) -> Result<Vec<StoreRecord>>;
    // -- new stable speaker API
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

    async fn migrate_agent_voices(&self) -> Result<()> {
        let table_exists = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'store_audio_pipeline_voice_profiles')",
        )
        .fetch_one(&self.pool)
        .await?;

        if !table_exists {
            return Ok(());
        }

        let already_migrated = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM speakers WHERE role = 'agent' LIMIT 1)",
        )
        .fetch_one(&self.pool)
        .await?;

        if already_migrated {
            return Ok(());
        }

        tracing::info!("migrating agent voices from voice_profiles to new schema");

        let rows = sqlx::query_as::<_, AgentVoiceRow>(
            r"
            SELECT vp.data->>'label' AS label, vp.embedding AS emb
            FROM store_audio_pipeline_voice_profiles vp
            WHERE vp.data->>'role' = 'agent'
              AND vp.data->>'label' IS NOT NULL
              AND vp.embedding IS NOT NULL
            ",
        )
        .fetch_all(&self.pool)
        .await?;

        for row in rows {
            let speaker_id = self.upsert_speaker(&row.label, "agent").await?;
            if let Some(emb) = &row.emb {
                let emb_vec: Vec<f32> = emb.clone().into();
                self.insert_embedding(speaker_id, &emb_vec).await?;
            }
            tracing::info!(speaker_id = %speaker_id, label = %row.label, "migrated agent voice");
        }

        Ok(())
    }

    async fn migrate_conversation_facts(&self) -> Result<()> {
        let table_exists = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM information_schema.tables WHERE table_name = 'speaker_facts')",
        )
        .fetch_one(&self.pool)
        .await?;

        if !table_exists {
            return Ok(());
        }

        let already_done = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM conversation_turns LIMIT 1)",
        )
        .fetch_one(&self.pool)
        .await?;

        if already_done {
            return Ok(());
        }

        let fact_rows = sqlx::query_scalar::<_, String>(
            "SELECT value FROM speaker_facts WHERE key = '_last_conversation'",
        )
        .fetch_all(&self.pool)
        .await?;

        for blob in fact_rows {
            let turns: Vec<serde_json::Value> = match serde_json::from_str(&blob) {
                Ok(v) => v,
                Err(_) => continue,
            };

            for turn in turns {
                let speaker_id_str = turn["speaker_id"].as_str().unwrap_or("");
                let speaker_id: Uuid = match speaker_id_str.parse() {
                    Ok(id) => id,
                    Err(_) => continue,
                };
                let role = if turn["role"].as_str() == Some("agent") { "agent" } else { "user" };
                let label = turn["speaker"].as_str().map(|s| s.to_string());
                let text = turn["text"].as_str().unwrap_or("").to_string();

                let _ = sqlx::query(
                    "INSERT INTO conversation_turns (speaker_id, session_id, role, speaker_label, text)
                     VALUES ($1, $2, $3, $4, $5)",
                )
                .bind(speaker_id)
                .bind("_migrated_")
                .bind(role)
                .bind(&label)
                .bind(&text)
                .execute(&self.pool)
                .await;
            }
        }

        let _ = sqlx::query("DELETE FROM speaker_facts WHERE key = '_last_conversation'")
            .execute(&self.pool)
            .await;

        tracing::info!("migrated conversation facts to conversation_turns");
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
struct AgentVoiceRow {
    label: String,
    emb: Option<pgvector::Vector>,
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
            CREATE TABLE IF NOT EXISTS ai_memory_stores (
                agent_id TEXT NOT NULL,
                name TEXT NOT NULL,
                embedding_dimensions INTEGER,
                indexed_fields JSONB NOT NULL DEFAULT '[]'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (agent_id, name)
            )
            ",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r"ALTER TABLE ai_memory_stores ADD COLUMN IF NOT EXISTS indexed_fields JSONB NOT NULL DEFAULT '[]'::jsonb",
        )
        .execute(&self.pool)
        .await?;

        // New stable speaker schema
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

        self.migrate_conversation_facts().await?;

        Ok(())
    }

    async fn create_store(&self, agent_id: &str, name: &str, config: StoreConfig) -> Result<()> {
        let exists = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM ai_memory_stores WHERE agent_id = $1 AND name = $2)",
        )
        .bind(agent_id)
        .bind(name)
        .fetch_one(&self.pool)
        .await?;

        if exists {
            return Err(StoreError::AlreadyExists(name.to_string()));
        }

        let table_name = table_name(agent_id, name);
        let mut create_sql = format!(
            r"
            CREATE TABLE {table_name} (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                data JSONB NOT NULL DEFAULT '{{}}'::jsonb
            ",
        );

        if let Some(dims) = config.embedding_dimensions {
            let col = format!(",\n                embedding vector({dims})");
            create_sql.push_str(&col);
        }

        create_sql.push_str("\n            )");

        sqlx::query(&create_sql).execute(&self.pool).await?;

        for field in &config.indexed_fields {
            validate_field_name(field)?;
            let idx_name = format!("idx_{table_name}_{field}");
            let idx_sql = format!(
                r"CREATE INDEX {idx_name} ON {table_name} ((data->>'{field}'))",
            );
            if let Err(e) = sqlx::query(&idx_sql).execute(&self.pool).await {
                tracing::warn!("failed to create index for field '{field}': {e}");
            }
        }

        let indexed_json = serde_json::to_value(&config.indexed_fields).unwrap();

        sqlx::query(
            "INSERT INTO ai_memory_stores (agent_id, name, embedding_dimensions, indexed_fields) VALUES ($1, $2, $3, $4)",
        )
        .bind(agent_id)
        .bind(name)
        .bind(config.embedding_dimensions.map(|d| i32::try_from(d).expect("embedding dimension too large")))
        .bind(&indexed_json)
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    async fn list_stores(&self, agent_id: &str) -> Result<Vec<String>> {
        let rows = sqlx::query_scalar::<_, String>(
            "SELECT name FROM ai_memory_stores WHERE agent_id = $1 ORDER BY name",
        )
        .bind(agent_id)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows)
    }

    async fn get_store_config(&self, agent_id: &str, name: &str) -> Result<StoreConfig> {
        let row = sqlx::query_as::<_, StoreConfigRow>(
            "SELECT embedding_dimensions, indexed_fields FROM ai_memory_stores WHERE agent_id = $1 AND name = $2",
        )
        .bind(agent_id)
        .bind(name)
        .fetch_optional(&self.pool)
        .await?;

        match row {
            None => Err(StoreError::NotFound(name.to_string())),
            Some(row) => {
                let fields: Vec<String> = serde_json::from_value(row.indexed_fields).unwrap();
                Ok(StoreConfig {
                    embedding_dimensions: row.embedding_dimensions.map(|d| u32::try_from(d).expect("embedding dimension overflow")),
                    indexed_fields: fields,
                })
            }
        }
    }

    async fn drop_store(&self, agent_id: &str, name: &str) -> Result<()> {
        let table_name = table_name(agent_id, name);
        let drop_sql = format!("DROP TABLE IF EXISTS {table_name}");
        sqlx::query(&drop_sql).execute(&self.pool).await?;

        sqlx::query("DELETE FROM ai_memory_stores WHERE agent_id = $1 AND name = $2")
            .bind(agent_id)
            .bind(name)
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

    async fn insert_item(&self, agent_id: &str, store: &str, data: Value, embedding: Option<Vector>) -> Result<StoreRecord> {
        let table_name = table_name(agent_id, store);

        let config = self.get_store_config(agent_id, store).await?;
        let has_embeddings = config.embedding_dimensions.is_some();

        if embedding.is_some() && !has_embeddings {
            return Err(StoreError::EmbeddingsNotEnabled(store.to_string()));
        }

        if !has_embeddings {
            let insert_sql = format!(
                r"
                INSERT INTO {table_name} (data)
                VALUES ($1)
                RETURNING id, created_at, updated_at, data, NULL::vector AS embedding
                ",
            );

            let record = sqlx::query_as::<_, StoreRecordRow>(&insert_sql)
                .bind(&data)
                .fetch_one(&self.pool)
                .await?;

            return Ok(record.into());
        }

        let insert_sql = format!(
            r"
            INSERT INTO {table_name} (data, embedding)
            VALUES ($1, $2)
            RETURNING id, created_at, updated_at, data, embedding
            ",
        );

        let record = sqlx::query_as::<_, StoreRecordRow>(&insert_sql)
            .bind(&data)
            .bind(&embedding)
            .fetch_one(&self.pool)
            .await?;

        Ok(record.into())
    }

    async fn query_items(&self, agent_id: &str, store: &str, filters: &[(&str, &str)]) -> Result<Vec<StoreRecord>> {
        let table_name = table_name(agent_id, store);

        let config = self.get_store_config(agent_id, store).await?;
        let has_embeddings = config.embedding_dimensions.is_some();

        for (field, _) in filters {
            validate_field_name(field)?;
        }

        let select_columns = if has_embeddings {
            "id, created_at, updated_at, data, embedding"
        } else {
            "id, created_at, updated_at, data, NULL::vector AS embedding"
        };

        let where_clause = if filters.is_empty() {
            String::new()
        } else {
            let conditions: Vec<String> = filters.iter()
                .enumerate()
                .map(|(i, (field, _))| {
                    format!("data->>'{field}' = ${}", i + 1)
                })
                .collect();
            format!("WHERE {}", conditions.join(" AND "))
        };

        let query_sql = format!(
            r"
            SELECT {select_columns}
            FROM {table_name}
            {where_clause}
            ORDER BY created_at DESC
            ",
        );

        let mut query = sqlx::query_as::<_, StoreRecordRow>(&query_sql);
        for (_, value) in filters {
            query = query.bind(value);
        }

        let rows = query.fetch_all(&self.pool).await?;

        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn get_item(&self, agent_id: &str, store: &str, id: Uuid) -> Result<Option<StoreRecord>> {
        let table_name = table_name(agent_id, store);

        let config = self.get_store_config(agent_id, store).await?;
        let has_embeddings = config.embedding_dimensions.is_some();

        let query_sql = if has_embeddings {
            format!(
                r"
                SELECT id, created_at, updated_at, data, embedding
                FROM {table_name}
                WHERE id = $1
                ",
            )
        } else {
            format!(
                r"
                SELECT id, created_at, updated_at, data, NULL::vector AS embedding
                FROM {table_name}
                WHERE id = $1
                ",
            )
        };

        let row = sqlx::query_as::<_, StoreRecordRow>(&query_sql)
            .bind(id)
            .fetch_optional(&self.pool)
            .await?;

        Ok(row.map(Into::into))
    }

    async fn update_item(&self, agent_id: &str, store: &str, id: Uuid, data: Value, embedding: Option<Vector>) -> Result<Option<StoreRecord>> {
        let table_name = table_name(agent_id, store);

        let config = self.get_store_config(agent_id, store).await?;
        let has_embeddings = config.embedding_dimensions.is_some();

        if embedding.is_some() && !has_embeddings {
            return Err(StoreError::EmbeddingsNotEnabled(store.to_string()));
        }

        let row = if let Some(emb) = embedding {
            sqlx::query_as::<_, StoreRecordRow>(&format!(
                r"
                UPDATE {table_name}
                SET data = $1, embedding = $2, updated_at = now()
                WHERE id = $3
                RETURNING id, created_at, updated_at, data, embedding
                ",
            ))
            .bind(&data)
            .bind(emb)
            .bind(id)
            .fetch_optional(&self.pool)
            .await?
        } else if has_embeddings {
            sqlx::query_as::<_, StoreRecordRow>(&format!(
                r"
                UPDATE {table_name}
                SET data = $1, updated_at = now()
                WHERE id = $2
                RETURNING id, created_at, updated_at, data, embedding
                ",
            ))
            .bind(&data)
            .bind(id)
            .fetch_optional(&self.pool)
            .await?
        } else {
            sqlx::query_as::<_, StoreRecordRow>(&format!(
                r"
                UPDATE {table_name}
                SET data = $1, updated_at = now()
                WHERE id = $2
                RETURNING id, created_at, updated_at, data, NULL::vector AS embedding
                ",
            ))
            .bind(&data)
            .bind(id)
            .fetch_optional(&self.pool)
            .await?
        };

        Ok(row.map(Into::into))
    }

    async fn delete_item(&self, agent_id: &str, store: &str, id: Uuid) -> Result<bool> {
        let table_name = table_name(agent_id, store);

        self.get_store_config(agent_id, store).await?;

        let delete_sql = format!("DELETE FROM {table_name} WHERE id = $1");

        let result = sqlx::query(&delete_sql)
            .bind(id)
            .execute(&self.pool)
            .await?;

        Ok(result.rows_affected() > 0)
    }

    async fn search_items(
        &self,
        agent_id: &str,
        store: &str,
        embedding: &Vector,
        limit: i64,
        max_distance: Option<f64>,
    ) -> Result<Vec<SearchResult>> {
        let table_name = table_name(agent_id, store);

        let config = self.get_store_config(agent_id, store).await?;
        if config.embedding_dimensions.is_none() {
            return Err(StoreError::EmbeddingsNotEnabled(store.to_string()));
        }

        let search_sql = format!(
            r"
            SELECT id, created_at, updated_at, data, embedding,
                   embedding <=> $1::vector AS distance
            FROM {table_name}
            WHERE embedding IS NOT NULL
              AND ($3 IS NULL OR embedding <=> $1::vector < $3)
            ORDER BY distance
            LIMIT $2
            ",
        );

        let rows = sqlx::query_as::<_, SearchResultRow>(&search_sql)
            .bind(embedding)
            .bind(limit)
            .bind(max_distance)
            .fetch_all(&self.pool)
            .await?;

        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn batch_insert_items(&self, agent_id: &str, store: &str, items: Vec<(Value, Option<Vector>)>) -> Result<Vec<StoreRecord>> {
        let table_name = table_name(agent_id, store);

        let config = self.get_store_config(agent_id, store).await?;
        let has_embeddings = config.embedding_dimensions.is_some();

        if items.is_empty() {
            return Ok(Vec::new());
        }

        for (_, emb) in &items {
            if emb.is_some() && !has_embeddings {
                return Err(StoreError::EmbeddingsNotEnabled(store.to_string()));
            }
        }

        if has_embeddings {
            let placeholders: Vec<String> = items.iter().enumerate()
                .map(|(i, _)| format!("(${}, ${})", 2 * i + 1, 2 * i + 2))
                .collect();

            let sql = format!(
                "INSERT INTO {table_name} (data, embedding) VALUES {} RETURNING id, created_at, updated_at, data, embedding",
                placeholders.join(", "),
            );

            let mut query = sqlx::query_as::<_, StoreRecordRow>(&sql);
            for (data, embedding) in &items {
                query = query.bind(data).bind(embedding);
            }

            let rows = query.fetch_all(&self.pool).await?;
            Ok(rows.into_iter().map(Into::into).collect())
        } else {
            let placeholders: Vec<String> = items.iter().enumerate()
                .map(|(i, _)| format!("(${})", i + 1))
                .collect();

            let sql = format!(
                "INSERT INTO {table_name} (data) VALUES {} RETURNING id, created_at, updated_at, data, NULL::vector AS embedding",
                placeholders.join(", "),
            );

            let mut query = sqlx::query_as::<_, StoreRecordRow>(&sql);
            for (data, _) in &items {
                query = query.bind(data);
            }

            let rows = query.fetch_all(&self.pool).await?;
             Ok(rows.into_iter().map(Into::into).collect())
        }
    }

    // -- new stable speaker API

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

fn table_name(agent_id: &str, name: &str) -> String {
    let a = sanitize(agent_id);
    let s = sanitize(name);
    format!("store_{a}_{s}")
}

fn sanitize(s: &str) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(s.len() * 2);
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            result.push(c.to_ascii_lowercase());
        } else if c == '_' {
            result.push_str("__");
        } else {
            result.push('_');
            for b in (c as u32).to_be_bytes() {
                let _ = write!(result, "{b:02x}");
            }
            result.push('_');
        }
    }
    if result.is_empty() {
        result.push_str("empty");
    }
    result
}

fn validate_field_name(field: &str) -> Result<()> {
    if field.is_empty() || !field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(StoreError::InvalidFieldName(field.to_string()));
    }
    Ok(())
}

#[derive(Debug, sqlx::FromRow)]
struct StoreConfigRow {
    embedding_dimensions: Option<i32>,
    indexed_fields: serde_json::Value,
}

#[derive(Debug, sqlx::FromRow)]
struct StoreRecordRow {
    id: Uuid,
    created_at: chrono::DateTime<chrono::Utc>,
    updated_at: chrono::DateTime<chrono::Utc>,
    data: Value,
    embedding: Option<Vector>,
}

impl From<StoreRecordRow> for StoreRecord {
    fn from(row: StoreRecordRow) -> Self {
        Self {
            id: row.id,
            created_at: row.created_at,
            updated_at: row.updated_at,
            data: row.data,
            embedding: row.embedding,
        }
    }
}

#[derive(Debug, sqlx::FromRow)]
struct SearchResultRow {
    id: Uuid,
    created_at: chrono::DateTime<chrono::Utc>,
    updated_at: chrono::DateTime<chrono::Utc>,
    data: Value,
    embedding: Option<Vector>,
    distance: f64,
}

impl From<SearchResultRow> for SearchResult {
    fn from(row: SearchResultRow) -> Self {
        Self {
            id: row.id,
            created_at: row.created_at,
            updated_at: row.updated_at,
            data: row.data,
            embedding: row.embedding,
            distance: row.distance,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    use testcontainers::runners::AsyncRunner;
    use testcontainers::core::ContainerPort;
    use testcontainers::ImageExt;

    const TEST_AGENT: &str = "test_agent";

    async fn setup_storage() -> (PostgresStorage, testcontainers::ContainerAsync<testcontainers::GenericImage>) {
        let container = testcontainers::GenericImage::new("pgvector/pgvector", "pg17")
            .with_exposed_port(ContainerPort::Tcp(5432))
            .with_env_var("POSTGRES_USER", "postgres")
            .with_env_var("POSTGRES_PASSWORD", "postgres")
            .with_env_var("POSTGRES_DB", "test")
            .start()
            .await
            .expect("Failed to start postgres container");

        let port = container.get_host_port_ipv4(5432).await.expect("Failed to get port");
        let url = format!("postgres://postgres:postgres@127.0.0.1:{port}/test");

        let pool = connect_with_retry(&url, 10).await;

        let storage = PostgresStorage::new(pool);
        storage.initialize().await.expect("Failed to initialize storage");

        (storage, container)
    }

    async fn connect_with_retry(url: &str, max_retries: u32) -> PgPool {
        for attempt in 1..=max_retries {
            match PgPool::connect(url).await {
                Ok(pool) => return pool,
                Err(e) => {
                    if attempt < max_retries {
                        tracing::warn!("DB connection attempt {attempt} failed: {e}, retrying...");
                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    } else {
                        panic!("Failed to connect to postgres after {max_retries} attempts: {e}");
                    }
                }
            }
        }
        unreachable!()
    }

    #[tokio::test]
    async fn test_health_check() {
        let (storage, _container) = setup_storage().await;
        let result = storage.health_check().await.unwrap();
        assert_eq!(result, "ok");
    }

    #[tokio::test]
    async fn test_create_and_list_store() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "test_store", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();
        let stores = storage.list_stores(TEST_AGENT).await.unwrap();
        assert!(stores.contains(&"test_store".to_string()));
    }

    #[tokio::test]
    async fn test_agent_isolation() {
        let (storage, _container) = setup_storage().await;
        storage.create_store("agent_a", "shared_name", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();
        storage.create_store("agent_b", "shared_name", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let a_stores = storage.list_stores("agent_a").await.unwrap();
        let b_stores = storage.list_stores("agent_b").await.unwrap();
        assert_eq!(a_stores.len(), 1);
        assert_eq!(b_stores.len(), 1);
    }

    #[tokio::test]
    async fn test_create_duplicate_store_fails() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "unique_store", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();
        let err = storage.create_store(TEST_AGENT, "unique_store", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap_err();
        assert!(matches!(err, StoreError::AlreadyExists(_)));
    }

    #[tokio::test]
    async fn test_drop_store() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "ephemeral", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();
        storage.drop_store(TEST_AGENT, "ephemeral").await.unwrap();
        let stores = storage.list_stores(TEST_AGENT).await.unwrap();
        assert!(!stores.contains(&"ephemeral".to_string()));
    }

    #[tokio::test]
    async fn test_insert_and_query_items() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "conversations", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let data = json!({"role": "user", "content": "Hello"});
        let record = storage
            .insert_item(TEST_AGENT, "conversations", data.clone(), None)
            .await
            .unwrap();

        assert_eq!(record.data, data);

        let items = storage.query_items(TEST_AGENT, "conversations", &[]).await.unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].data, data);
    }

    #[tokio::test]
    async fn test_get_item_by_id() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "notes", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let data = json!({"text": "buy milk"});
        let inserted = storage.insert_item(TEST_AGENT, "notes", data.clone(), None).await.unwrap();

        let found = storage.get_item(TEST_AGENT, "notes", inserted.id).await.unwrap();
        assert!(found.is_some());
        assert_eq!(found.unwrap().data, data);
    }

    #[tokio::test]
    async fn test_update_item() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "tasks", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let original = json!({"status": "pending"});
        let inserted = storage.insert_item(TEST_AGENT, "tasks", original, None).await.unwrap();

        let updated_data = json!({"status": "done"});
        let updated = storage
            .update_item(TEST_AGENT, "tasks", inserted.id, updated_data.clone(), None)
            .await
            .unwrap();

        assert!(updated.is_some());
        assert_eq!(updated.unwrap().data, updated_data);
    }

    #[tokio::test]
    async fn test_delete_item() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "temp", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let inserted = storage
            .insert_item(TEST_AGENT, "temp", json!({"x": 1}), None)
            .await
            .unwrap();

        let deleted = storage.delete_item(TEST_AGENT, "temp", inserted.id).await.unwrap();
        assert!(deleted);

        let items = storage.query_items(TEST_AGENT, "temp", &[]).await.unwrap();
        assert!(items.is_empty());
    }

    #[tokio::test]
    async fn test_insert_into_nonexistent_store_fails() {
        let (storage, _container) = setup_storage().await;
        let err = storage
            .insert_item(TEST_AGENT, "nonexistent", json!({"x": 1}), None)
            .await
            .unwrap_err();
        assert!(matches!(err, StoreError::NotFound(_)));
    }

    #[tokio::test]
    async fn test_create_store_with_embeddings() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "vectors", StoreConfig { embedding_dimensions: Some(3), indexed_fields: vec![] }).await.unwrap();

        let config = storage.get_store_config(TEST_AGENT, "vectors").await.unwrap();
        assert_eq!(config.embedding_dimensions, Some(3));
    }

    #[tokio::test]
    async fn test_insert_with_embedding() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "vectors", StoreConfig { embedding_dimensions: Some(3), indexed_fields: vec![] }).await.unwrap();

        let v = Vector::from(vec![1.0, 2.0, 3.0]);
        let data = json!({"label": "test"});
        let record = storage
            .insert_item(TEST_AGENT, "vectors", data.clone(), Some(v))
            .await
            .unwrap();

        assert_eq!(record.data, data);
        assert!(record.embedding.is_some());
    }

    #[tokio::test]
    async fn test_insert_embedding_into_non_vector_store_fails() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "plain", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let v = Vector::from(vec![1.0, 2.0, 3.0]);
        let err = storage
            .insert_item(TEST_AGENT, "plain", json!({"x": 1}), Some(v))
            .await
            .unwrap_err();

        assert!(matches!(err, StoreError::EmbeddingsNotEnabled(_)));
    }

    #[tokio::test]
    async fn test_vector_search() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "semantic", StoreConfig { embedding_dimensions: Some(3), indexed_fields: vec![] }).await.unwrap();

        // Insert items with known embeddings
        let items = vec![
            (vec![1.0, 0.0, 0.0], json!({"text": "x-axis"})),
            (vec![0.0, 1.0, 0.0], json!({"text": "y-axis"})),
            (vec![0.0, 0.0, 1.0], json!({"text": "z-axis"})),
        ];

        for (emb, data) in &items {
            storage
                .insert_item(TEST_AGENT, "semantic", data.clone(), Some(Vector::from(emb.clone())))
                .await
                .unwrap();
        }

        // Search for items close to x-axis
        let query = Vector::from(vec![0.9, 0.1, 0.0]);
        let results = storage
            .search_items(TEST_AGENT, "semantic", &query, 3, None)
            .await
            .unwrap();

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].data["text"], "x-axis");
        assert!(results[0].distance < results[1].distance);
    }

    #[tokio::test]
    async fn test_search_with_max_distance() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "filtered", StoreConfig { embedding_dimensions: Some(3), indexed_fields: vec![] }).await.unwrap();

        let items = vec![
            (vec![1.0, 0.0, 0.0], json!({"text": "close"})),
            (vec![1.0, 0.1, 0.0], json!({"text": "near"})),
            (vec![-1.0, 0.0, 0.0], json!({"text": "far"})),
        ];

        for (emb, data) in &items {
            storage
                .insert_item(TEST_AGENT, "filtered", data.clone(), Some(Vector::from(emb.clone())))
                .await
                .unwrap();
        }

        let query = Vector::from(vec![1.0, 0.0, 0.0]);
        let results = storage
            .search_items(TEST_AGENT, "filtered", &query, 10, Some(0.5))
            .await
            .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].data["text"], "close");
        assert_eq!(results[1].data["text"], "near");
    }

    #[tokio::test]
    async fn test_search_on_non_vector_store_fails() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "plain", StoreConfig { embedding_dimensions: None, indexed_fields: vec![] }).await.unwrap();

        let query = Vector::from(vec![1.0, 2.0, 3.0]);
        let err = storage
            .search_items(TEST_AGENT, "plain", &query, 10, None)
            .await
            .unwrap_err();

        assert!(matches!(err, StoreError::EmbeddingsNotEnabled(_)));
    }

    #[tokio::test]
    async fn test_query_with_filters() {
        let (storage, _container) = setup_storage().await;
        storage.create_store(TEST_AGENT, "filtered_data", StoreConfig {
            embedding_dimensions: None,
            indexed_fields: vec!["user_id".into()],
        }).await.unwrap();

        storage.insert_item(TEST_AGENT, "filtered_data", json!({"user_id": "a", "val": 1}), None).await.unwrap();
        storage.insert_item(TEST_AGENT, "filtered_data", json!({"user_id": "a", "val": 2}), None).await.unwrap();
        storage.insert_item(TEST_AGENT, "filtered_data", json!({"user_id": "b", "val": 3}), None).await.unwrap();

        let items = storage.query_items(TEST_AGENT, "filtered_data", &[("user_id", "a")]).await.unwrap();
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|i| i.data["user_id"] == "a"));

        let items = storage.query_items(TEST_AGENT, "filtered_data", &[]).await.unwrap();
        assert_eq!(items.len(), 3);
    }
}
