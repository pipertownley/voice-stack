use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use crate::config::AiMemoryConfig;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerRole {
    User,
    Agent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerMatchResult {
    pub speaker_id: Uuid,
    pub speaker_name: Option<String>,
    pub speaker_role: String,
    pub distance: f64,
}

pub struct AiMemoryClient {
    client: reqwest::Client,
    config: AiMemoryConfig,
}

impl AiMemoryClient {
    pub fn new(client: reqwest::Client, config: AiMemoryConfig) -> Self {
        Self { client, config }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.config.url)
    }

    fn header_value(&self) -> String {
        self.config.agent_id.clone()
    }

    /// Search voice_embeddings pool for the closest speaker match.
    /// Returns the best match if distance < max_distance, else None.
    pub async fn identify_speaker(
        &self,
        embedding: &[f32],
        max_distance: Option<f64>,
    ) -> anyhow::Result<Option<SpeakerMatchResult>> {
        let mut body = json!({ "embedding": embedding, "limit": 3 });
        if let Some(d) = max_distance {
            body["max_distance"] = json!(d);
        }

        let response = self
            .client
            .post(self.url("/embeddings/search"))
            .header("X-Agent-Id", self.header_value())
            .json(&body)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("identify_speaker failed: {status} {body}");
        }

        let results: Vec<SpeakerMatchResult> = response.json().await?;
        Ok(results.into_iter().next())
    }

    /// Create a new user speaker (anonymous, no name) and insert first embedding.
    pub async fn create_user_speaker(
        &self,
        embedding: &[f32],
    ) -> anyhow::Result<Uuid> {
        let response = self
            .client
            .post(self.url("/speakers/user"))
            .header("X-Agent-Id", self.header_value())
            .json(&json!({}))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("create_user_speaker failed: {status} {body}");
        }

        let v: serde_json::Value = response.json().await?;
        let speaker_id: Uuid = v["speaker_id"].as_str()
            .ok_or_else(|| anyhow::anyhow!("missing speaker_id"))?
            .parse()?;

        self.insert_embedding(speaker_id, embedding).await?;
        Ok(speaker_id)
    }

    /// Add an embedding to a speaker's pool.
    pub async fn insert_embedding(
        &self,
        speaker_id: Uuid,
        embedding: &[f32],
    ) -> anyhow::Result<()> {
        let response = self
            .client
            .post(self.url(&format!("/speakers/{speaker_id}/embeddings")))
            .header("X-Agent-Id", self.header_value())
            .json(&json!({ "embedding": embedding }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("insert_embedding failed: {status} {body}");
        }
        Ok(())
    }

    /// Upsert an agent speaker and add embedding to pool.
    pub async fn enroll_agent(
        &self,
        label: &str,
        embedding: &[f32],
    ) -> anyhow::Result<Uuid> {
        let response = self
            .client
            .post(self.url("/speakers"))
            .header("X-Agent-Id", self.header_value())
            .json(&json!({ "name": label, "role": "agent" }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("enroll_agent failed: {status} {body}");
        }

        let v: serde_json::Value = response.json().await?;
        let speaker_id: Uuid = v["speaker_id"].as_str()
            .ok_or_else(|| anyhow::anyhow!("missing speaker_id"))?
            .parse()?;

        self.insert_embedding(speaker_id, embedding).await?;
        Ok(speaker_id)
    }

    /// Update speaker's display name.
    pub async fn set_speaker_name(
        &self,
        speaker_id: Uuid,
        name: &str,
    ) -> anyhow::Result<()> {
        let response = self
            .client
            .put(self.url(&format!("/speakers/{speaker_id}/name")))
            .header("X-Agent-Id", self.header_value())
            .json(&json!({ "name": name }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("set_speaker_name failed: {status} {body}");
        }
        Ok(())
    }

    /// Store a fact about a speaker.
    pub async fn upsert_fact(
        &self,
        speaker_id: Uuid,
        key: &str,
        value: &str,
    ) -> anyhow::Result<()> {
        let response = self
            .client
            .post(self.url(&format!("/speakers/{speaker_id}/facts")))
            .header("X-Agent-Id", self.header_value())
            .json(&json!({ "key": key, "value": value }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("upsert_fact failed: {status} {body}");
        }
        Ok(())
    }

    /// Get a specific fact for a speaker.
    pub async fn get_fact(
        &self,
        speaker_id: Uuid,
        key: &str,
    ) -> anyhow::Result<Option<String>> {
        let response = self
            .client
            .get(self.url(&format!("/speakers/{speaker_id}/facts/{key}")))
            .header("X-Agent-Id", self.header_value())
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("get_fact failed: {status} {body}");
        }

        let v: serde_json::Value = response.json().await?;
        Ok(v["value"].as_str().map(|s| s.to_string()))
    }

    /// List all facts for a speaker.
    pub async fn list_facts(
        &self,
        speaker_id: Uuid,
    ) -> anyhow::Result<Vec<SpeakerFact>> {
        let response = self
            .client
            .get(self.url(&format!("/speakers/{speaker_id}/facts")))
            .header("X-Agent-Id", self.header_value())
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("list_facts failed: {status} {body}");
        }

        let facts: Vec<SpeakerFact> = response.json().await?;
        Ok(facts)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeakerFact {
    pub key: String,
    pub value: String,
}
