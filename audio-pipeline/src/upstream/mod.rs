use serde::{Deserialize, Serialize};

use crate::whisper;

pub mod http;
pub mod mock;

/// A combined result for one speech segment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentResult {
    pub session_id: uuid::Uuid,
    pub segment: SegmentInterval,
    pub transcript: whisper::Transcript,
    pub speaker_id: uuid::Uuid,
    pub speaker_label: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SegmentInterval {
    pub start_ms: u64,
    pub end_ms: u64,
}

impl SegmentResult {
    pub fn new(
        session_id: uuid::Uuid,
        segment: SegmentInterval,
        transcript: whisper::Transcript,
        speaker_id: uuid::Uuid,
        speaker_label: Option<String>,
    ) -> Self {
        Self {
            session_id,
            segment,
            transcript,
            speaker_id,
            speaker_label,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentResponse {
    pub text: String,
    #[serde(default)]
    pub thinking: Option<String>,
}

#[async_trait::async_trait]
pub trait UpstreamSender: Send + Sync {
    async fn send(&self, result: SegmentResult) -> anyhow::Result<Option<AgentResponse>>;
}
