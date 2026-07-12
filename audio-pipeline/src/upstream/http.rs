use super::{AgentResponse, SegmentResult, UpstreamSender};
use crate::config::UpstreamConfig;

pub struct HttpUpstreamSender {
    client: reqwest::Client,
    config: UpstreamConfig,
}

impl HttpUpstreamSender {
    #[must_use]
    pub fn new(client: reqwest::Client, config: UpstreamConfig) -> Self {
        Self { client, config }
    }
}

#[async_trait::async_trait]
impl UpstreamSender for HttpUpstreamSender {
    async fn send(&self, result: SegmentResult) -> anyhow::Result<Option<AgentResponse>> {
        let session_id = result.session_id;
        let turn_id = result.turn_id;
        let request_body = serde_json::to_string(&result).unwrap_or_default();

        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %self.config.url,
            body_size = request_body.len(),
            "outgoing request"
        );

        let start = std::time::Instant::now();
        let mut request = self
            .client
            .post(&self.config.url)
            .json(&result)
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms));

        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }

        if let Some(profile_id) = &result.agent_profile_id {
            request = request.header("X-Agent-Profile", profile_id);
        }

        let response = request.send().await?;
        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status,
                duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("upstream returned {status}: {body}");
        }

        let body = response.text().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status,
            duration_ms,
            body_size = body.len(),
            "outgoing response"
        );

        if body.is_empty() {
            return Ok(None);
        }

        match serde_json::from_str::<AgentResponse>(&body) {
            Ok(agent_resp) => {
                tracing::debug!(
                    %session_id, %turn_id,
                    response_text = %agent_resp.text,
                    "upstream agent response"
                );
                Ok(Some(agent_resp))
            }
            Err(_) => Ok(Some(AgentResponse {
                text: body,
                thinking: None,
                tool_calls: None,
            })),
        }
    }
}
