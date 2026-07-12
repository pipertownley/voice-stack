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
    #[must_use]
    pub fn new(client: reqwest::Client, config: AiMemoryConfig) -> Self {
        Self { client, config }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.config.url)
    }

    fn header_value(&self) -> String {
        self.config.agent_id.clone()
    }

    /// Search `voice_embeddings` pool for the closest speaker match.
    ///
    /// Returns the best match if distance < `max_distance`, else `None`.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails, the server returns a non-2xx
    /// status, or the response body cannot be deserialized.
    pub async fn identify_speaker(
        &self,
        embedding: &[f32],
        max_distance: Option<f64>,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Option<SpeakerMatchResult>> {
        let mut body = json!({ "embedding": embedding, "limit": 3, "role": "user" });
        if let Some(d) = max_distance {
            body["max_distance"] = json!(d);
        }

        let url = self.url("/embeddings/search");
        let start = std::time::Instant::now();
        tracing::info!(
            %session_id, %turn_id,
            method = "POST", url = %url,
            "outgoing request"
        );

        let response = self
            .client
            .post(&url)
            .header("X-Agent-Id", self.header_value())
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .json(&body)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status, duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("identify_speaker failed: {status} {body}");
        }

        let resp_body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            body_size = resp_body.len(),
            "outgoing response"
        );

        let results: Vec<SpeakerMatchResult> = serde_json::from_slice(&resp_body)?;
        Ok(results.into_iter().next())
    }

    /// Create a new user speaker (anonymous, no name) and insert first embedding.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails, the server returns a non-2xx
    /// status, or the `speaker_id` in the response is missing or invalid.
    pub async fn create_user_speaker(
        &self,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        let url = self.url("/speakers/user");
        let start = std::time::Instant::now();
        tracing::info!(
            %session_id, %turn_id,
            method = "POST", url = %url,
            "outgoing request"
        );

        let response = self
            .client
            .post(&url)
            .header("X-Agent-Id", self.header_value())
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .json(&json!({}))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status, duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("create_user_speaker failed: {status} {body}");
        }

        let resp_body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            body_size = resp_body.len(),
            "outgoing response"
        );

        let v: serde_json::Value = serde_json::from_slice(&resp_body)?;
        let speaker_id: Uuid = v["speaker_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing speaker_id"))?
            .parse()?;

        self.insert_embedding(speaker_id, embedding, session_id, turn_id)
            .await?;
        Ok(speaker_id)
    }

    /// Add an embedding to a speaker's pool.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails or the server returns a non-2xx
    /// status.
    pub async fn insert_embedding(
        &self,
        speaker_id: Uuid,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()> {
        let url = self.url(&format!("/speakers/{speaker_id}/embeddings"));
        let start = std::time::Instant::now();
        tracing::info!(
            %session_id, %turn_id,
            method = "POST", url = %url,
            "outgoing request"
        );

        let response = self
            .client
            .post(&url)
            .header("X-Agent-Id", self.header_value())
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .json(&json!({ "embedding": embedding }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status, duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("insert_embedding failed: {status} {body}");
        }

        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            "outgoing response"
        );
        Ok(())
    }

    /// Upsert an agent speaker and add embedding to pool.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails, the server returns a non-2xx
    /// status, or the `speaker_id` in the response is missing or invalid.
    pub async fn enroll_agent(
        &self,
        label: &str,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        let url = self.url("/speakers");
        let start = std::time::Instant::now();
        tracing::info!(
            %session_id, %turn_id,
            method = "POST", url = %url,
            "outgoing request"
        );

        let response = self
            .client
            .post(&url)
            .header("X-Agent-Id", self.header_value())
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .json(&json!({ "name": label, "role": "agent" }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status, duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("enroll_agent failed: {status} {body}");
        }

        let resp_body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            body_size = resp_body.len(),
            "outgoing response"
        );

        let v: serde_json::Value = serde_json::from_slice(&resp_body)?;
        let speaker_id: Uuid = v["speaker_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing speaker_id"))?
            .parse()?;

        self.insert_embedding(speaker_id, embedding, session_id, turn_id)
            .await?;
        Ok(speaker_id)
    }

    /// Update speaker's display name. Returns the canonical speaker_id
    /// (may differ from the input if a merge occurred).
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails or the server returns a non-2xx
    /// status.
    pub async fn set_speaker_name(
        &self,
        speaker_id: Uuid,
        name: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        let url = self.url(&format!("/speakers/{speaker_id}/name"));
        let start = std::time::Instant::now();
        tracing::info!(
            %session_id, %turn_id,
            method = "PUT", url = %url,
            "outgoing request"
        );

        let response = self
            .client
            .put(&url)
            .header("X-Agent-Id", self.header_value())
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .json(&json!({ "name": name }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status, duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("set_speaker_name failed: {status} {body}");
        }

        let resp_body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            body_size = resp_body.len(),
            "outgoing response"
        );

        let v: serde_json::Value = serde_json::from_slice(&resp_body)?;
        let canonical_id: Uuid = v["speaker_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing speaker_id in set_speaker_name response"))?
            .parse()?;
        Ok(canonical_id)
    }

    /// Store a fact about a speaker.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails or the server returns a non-2xx
    /// status.
    pub async fn upsert_memory(
        &self,
        speaker_id: Uuid,
        key: &str,
        content: serde_json::Value,
        category: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()> {
        let url = self.url(&format!("/speakers/{speaker_id}/memories"));
        let start = std::time::Instant::now();
        tracing::info!(
            %session_id, %turn_id,
            method = "POST", url = %url,
            "outgoing request"
        );

        let response = self
            .client
            .post(&url)
            .header("X-Agent-Id", self.header_value())
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .json(&json!({ "key": key, "content": content, "category": category }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status, duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("upsert_memory failed: {status} {body}");
        }

        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            "outgoing response"
        );
        Ok(())
    }
}
