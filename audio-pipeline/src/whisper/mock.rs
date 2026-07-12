use uuid::Uuid;

use super::{Transcript, WhisperClient};

/// A mock Whisper client that returns a fixed transcript.
pub struct MockWhisperClient {
    transcript: Transcript,
}

impl MockWhisperClient {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            transcript: Transcript {
                text: text.into(),
                ..Transcript::default()
            },
        }
    }
}

#[async_trait::async_trait]
impl WhisperClient for MockWhisperClient {
    async fn transcribe(
        &self,
        _samples: &[i16],
        _sample_rate: u32,
        _session_id: Uuid,
        _turn_id: Uuid,
    ) -> anyhow::Result<Transcript> {
        Ok(self.transcript.clone())
    }
}
