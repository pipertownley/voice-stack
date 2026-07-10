use serde::{Deserialize, Serialize};

use crate::whisper;

pub mod http;
pub mod mock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentResult {
    pub session_id: uuid::Uuid,
    pub transcript: whisper::Transcript,
    pub speaker_id: uuid::Uuid,
    pub speaker_label: Option<String>,
    #[serde(default)]
    pub seg_start_epoch_ms: i64,
    /// Monotonic instant when segment processing started. Not serialized to the upstream agent.
    #[serde(skip, default = "std::time::Instant::now")]
    pub seg_start: std::time::Instant,
}

impl SegmentResult {
    #[must_use]
    pub fn new(
        session_id: uuid::Uuid,
        transcript: whisper::Transcript,
        speaker_id: uuid::Uuid,
        speaker_label: Option<String>,
        seg_start_epoch_ms: i64,
        seg_start: std::time::Instant,
    ) -> Self {
        Self {
            session_id,
            transcript,
            speaker_id,
            speaker_label,
            seg_start_epoch_ms,
            seg_start,
        }
    }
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

#[async_trait::async_trait]
pub trait UpstreamSender: Send + Sync {
    async fn send(&self, result: SegmentResult) -> anyhow::Result<Option<AgentResponse>>;
}
