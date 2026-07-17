use serde_json::json;
use uuid::Uuid;

use crate::config::MemoryConfig;

pub struct MemoryClient {
    client: reqwest::Client,
    config: MemoryConfig,
}

impl MemoryClient {
    #[must_use]
    pub fn new(client: reqwest::Client, config: MemoryConfig) -> Self {
        Self { client, config }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.config.url)
    }

    fn header_value(&self) -> String {
        self.config.agent_id.clone()
    }

    /// Reassign all of `source`'s memories and turns to `target`.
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

    /// Set the speaker's display name.
    ///
    /// The name is a property on the speaker, not a stored "memory" — the
    /// memory-service holds the profile as a real graph now, and a name is
    /// the one singular, non-relational thing about a person.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails or the server returns a non-2xx
    /// status.
    pub async fn set_name(
        &self,
        speaker_id: Uuid,
        name: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()> {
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
            anyhow::bail!("set_name failed: {status} {body}");
        }

        tracing::info!(
            %session_id, %turn_id,
            status = %status, duration_ms,
            "outgoing response"
        );
        Ok(())
    }
}
