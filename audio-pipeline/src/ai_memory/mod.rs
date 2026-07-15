use serde_json::json;
use uuid::Uuid;

use crate::config::AiMemoryConfig;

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

    /// Reassign all of `source`'s memories, turns, and summaries to `target`.
    /// Called after the voice-identity service merges two speakers so the
    /// memory side follows the canonical id.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails or the server returns a
    /// non-2xx status.
    pub async fn merge_speakers(
        &self,
        source: Uuid,
        target: Uuid,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()> {
        let url = self.url(&format!("/speakers/{source}/merge-into/{target}"));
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
            anyhow::bail!("merge_speakers failed: {status} {body}");
        }

        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            "outgoing response"
        );
        Ok(())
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
