use serde::{Deserialize, Serialize};

use crate::whisper;

pub mod http;
pub mod mock;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentResult {
    pub session_id: uuid::Uuid,
    pub turn_id: uuid::Uuid,
    pub transcript: whisper::Transcript,
    pub speaker_id: uuid::Uuid,
    pub speaker_label: Option<String>,
    /// Whether this turn's speaker attribution is confident enough to form
    /// durable facts. Defaults true so a caller (or probe) that omits it is not
    /// silently suppressed; the pipeline sets it from the identity verdict.
    #[serde(default = "default_true")]
    pub trusted: bool,
    #[serde(default)]
    pub seg_start_epoch_ms: i64,
    /// Monotonic instant when segment processing started. Not serialized to the upstream agent.
    #[serde(skip, default = "std::time::Instant::now")]
    pub seg_start: std::time::Instant,
    /// Optional agent profile id selected for this session via the `?agent_id=` query param.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_profile_id: Option<String>,
    /// Per-session thinking override set via a `set_agent_config` client message, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_enabled_override: Option<bool>,
    /// Per-session reasoning-effort override set via a `set_agent_config` client message, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort_override: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
    pub result: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentResponse {
    pub text: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// One NDJSON line from a streaming agent response.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentStreamEvent {
    Delta {
        text: String,
    },
    ToolCall {
        name: String,
        arguments: String,
        result: String,
    },
    Final {
        text: String,
        #[serde(default)]
        thinking: Option<String>,
        #[serde(default)]
        tool_calls: Option<Vec<ToolCall>>,
    },
    Error {
        message: String,
    },
}

pub type AgentEventStream =
    std::pin::Pin<Box<dyn futures::Stream<Item = anyhow::Result<AgentStreamEvent>> + Send>>;

#[async_trait::async_trait]
pub trait UpstreamSender: Send + Sync {
    async fn send(&self, result: SegmentResult) -> anyhow::Result<Option<AgentResponse>>;

    /// Send a segment and receive agent events incrementally. The default
    /// implementation wraps `send` and yields at most one `Final` event, so
    /// non-streaming senders work unchanged.
    async fn send_stream(&self, result: SegmentResult) -> anyhow::Result<AgentEventStream> {
        let response = self.send(result).await?;
        let events: Vec<anyhow::Result<AgentStreamEvent>> = match response {
            Some(resp) => vec![Ok(AgentStreamEvent::Final {
                text: resp.text,
                thinking: resp.thinking,
                tool_calls: resp.tool_calls,
            })],
            None => vec![],
        };
        Ok(Box::pin(futures::stream::iter(events)))
    }
}
