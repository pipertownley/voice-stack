use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use crate::config::AiMemoryConfig;

const STORE_NAME: &str = "voice_profiles";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: Uuid,
    pub data: ProfileData,
    pub created_at: chrono::DateTime<chrono::Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileData {
    pub label: Option<String>,
    pub role: SpeakerRole,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerRole {
    User,
    Agent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchMatch {
    pub id: Uuid,
    pub data: ProfileData,
    pub distance: f64,
    pub embedding: Option<Vec<f32>>,
}

pub struct AiMemoryClient {
    client: reqwest::Client,
    config: AiMemoryConfig,
}

impl AiMemoryClient {
    pub fn new(client: reqwest::Client, config: AiMemoryConfig) -> Self {
        Self { client, config }
    }

    pub async fn ensure_store(&self) -> anyhow::Result<()> {
        // Must match the output dimension of the speaker-id model.
        // The local SpeakerEmbeddingCNN produces 128-dim embeddings.
        let embedding_dimensions: usize = std::env::var("SPEAKER_EMBEDDING_DIMENSIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let response = self
            .client
            .post(format!("{}/stores", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .json(&json!({
                "name": STORE_NAME,
                "embedding_dimensions": embedding_dimensions,
            }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if status.is_success() || status == reqwest::StatusCode::CONFLICT {
            Ok(())
        } else {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("ai-memory create store failed: {status} {body}");
        }
    }

    pub async fn insert_profile(
        &self,
        embedding: Vec<f32>,
        role: SpeakerRole,
        label: Option<String>,
    ) -> anyhow::Result<Uuid> {
        let response = self
            .client
            .post(format!("{}/stores/{STORE_NAME}/items", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .json(&json!({
                "data": ProfileData { label, role },
                "embedding": embedding,
            }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("ai-memory insert failed: {status} {body}");
        }

        let record: serde_json::Value = response.json().await?;
        let id = record["id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing id in ai-memory response"))?;
        Ok(id.parse()?)
    }

    pub async fn update_item_data(
        &self,
        id: Uuid,
        data: serde_json::Value,
    ) -> anyhow::Result<()> {
        let response = self
            .client
            .put(format!("{}/stores/{STORE_NAME}/items/{id}", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .json(&json!({"data": data}))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("update item failed: {status} {body}");
        }
        Ok(())
    }

    pub async fn list_items(
        &self,
        store: &str,
    ) -> anyhow::Result<Vec<VoiceProfile>> {
        let response = self
            .client
            .get(format!("{}/stores/{store}/items", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("ai-memory list items failed: {status} {body}");
        }

        let items: Vec<serde_json::Value> = response.json().await?;
        Ok(items
            .into_iter()
            .map(|v| VoiceProfile {
                id: v["id"].as_str().and_then(|s| s.parse().ok()).unwrap_or_else(Uuid::nil),
                data: serde_json::from_value(v["data"].clone()).unwrap_or(ProfileData {
                    label: None,
                    role: SpeakerRole::User,
                }),
                created_at: v["created_at"]
                    .as_str()
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| dt.with_timezone(&chrono::Utc))
                    .unwrap_or_else(|| chrono::Utc::now()),
                embedding: v["embedding"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()),
            })
            .collect())
    }

    pub async fn get_item(
        &self,
        store: &str,
        id: Uuid,
    ) -> anyhow::Result<Option<VoiceProfile>> {
        let response = self
            .client
            .get(format!("{}/stores/{store}/items/{id}", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("ai-memory get item failed: {status} {body}");
        }

        let v: serde_json::Value = response.json().await?;
        Ok(Some(VoiceProfile {
            id: v["id"].as_str().and_then(|s| s.parse().ok()).unwrap_or_else(Uuid::nil),
            data: serde_json::from_value(v["data"].clone()).unwrap_or(ProfileData {
                label: None,
                role: SpeakerRole::User,
            }),
            created_at: v["created_at"]
                .as_str()
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|| chrono::Utc::now()),
            embedding: v["embedding"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()),
        }))
    }

    pub async fn delete_item(
        &self,
        store: &str,
        id: Uuid,
    ) -> anyhow::Result<()> {
        let response = self
            .client
            .delete(format!("{}/stores/{store}/items/{id}", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("ai-memory delete item failed: {status} {body}");
        }
        Ok(())
    }

    pub async fn update_embedding(
        &self,
        id: Uuid,
        data: serde_json::Value,
        embedding: Vec<f32>,
    ) -> anyhow::Result<()> {
        let response = self
            .client
            .put(format!("{}/stores/{STORE_NAME}/items/{id}", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .json(&json!({
                "data": data,
                "embedding": embedding,
            }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("update embedding failed: {status} {body}");
        }
        Ok(())
    }

    pub async fn search(
        &self,
        embedding: &[f32],
        limit: usize,
        max_distance: Option<f64>,
    ) -> anyhow::Result<Vec<SearchMatch>> {
        let mut body = json!({
            "embedding": embedding,
            "limit": limit,
        });
        if let Some(dist) = max_distance {
            body["max_distance"] = json!(dist);
        }

        let response = self
            .client
            .post(format!("{}/stores/{STORE_NAME}/search", self.config.url))
            .header("X-Agent-Id", &self.config.agent_id)
            .json(&body)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("ai-memory search failed: {status} {body}");
        }

        let results: Vec<SearchResult> = response.json().await?;
        Ok(results
            .into_iter()
            .map(|r| SearchMatch {
                id: r.id,
                data: serde_json::from_value(r.data).unwrap_or(ProfileData {
                    label: None,
                    role: SpeakerRole::User,
                }),
                distance: r.distance,
                embedding: r.embedding,
            })
            .collect())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SearchResult {
    pub id: Uuid,
    pub data: serde_json::Value,
    pub distance: f64,
    pub embedding: Option<Vec<f32>>,
}
