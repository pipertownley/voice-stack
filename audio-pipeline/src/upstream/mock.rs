use tokio::sync::mpsc;
use tracing::info;

use super::{AgentResponse, SegmentResult, UpstreamSender};

/// An upstream sender that logs payloads and optionally forwards them to a channel.
/// Useful for development and testing.
pub struct MockUpstreamSender {
    tx: Option<mpsc::UnboundedSender<SegmentResult>>,
}

impl MockUpstreamSender {
    pub fn new() -> Self {
        Self { tx: None }
    }

    pub fn with_sender(tx: mpsc::UnboundedSender<SegmentResult>) -> Self {
        Self { tx: Some(tx) }
    }
}

impl Default for MockUpstreamSender {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl UpstreamSender for MockUpstreamSender {
    async fn send(&self, result: SegmentResult) -> anyhow::Result<Option<AgentResponse>> {
        info!(
            session_id = %result.session_id,
            start_ms = result.segment.start_ms,
            end_ms = result.segment.end_ms,
            text = %result.transcript.text,
            speaker_id = %result.speaker_id,
            "upstream mock send"
        );
        if let Some(tx) = &self.tx {
            let _ = tx.send(result);
        }
        Ok(None)
    }
}
