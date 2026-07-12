use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub mod mock;
pub mod openai;

/// Transcript result for a speech segment.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub no_speech_prob: Option<f32>,
    pub avg_logprob: Option<f32>,
    pub compression_ratio: Option<f32>,
}

#[async_trait::async_trait]
pub trait WhisperClient: Send + Sync {
    /// Transcribe a segment of 16-bit PCM audio.
    async fn transcribe(
        &self,
        samples: &[i16],
        sample_rate: u32,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Transcript>;
}
