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
        let mut request = self
            .client
            .post(&self.config.url)
            .json(&result)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms));

        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }

        if let Some(profile_id) = &result.agent_profile_id {
            request = request.header("X-Agent-Profile", profile_id);
        }

        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("upstream returned {status}: {body}");
        }

        let body = response.text().await.unwrap_or_default();
        if body.is_empty() {
            return Ok(None);
        }

        match serde_json::from_str::<AgentResponse>(&body) {
            Ok(agent_resp) => Ok(Some(agent_resp)),
            Err(_) => Ok(Some(AgentResponse {
                text: body,
                thinking: None,
                tool_calls: None,
            })),
        }
    }
}
