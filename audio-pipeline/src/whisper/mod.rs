use serde::{Deserialize, Serialize};

pub mod mock;
pub mod openai;

/// A single word with timestamps relative to the start of its parent segment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Word {
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// Transcript result for a speech segment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
    pub language: Option<String>,
}

#[async_trait::async_trait]
pub trait WhisperClient: Send + Sync {
    /// Transcribe a segment of 16-bit PCM audio.
    async fn transcribe(&self, samples: &[i16], sample_rate: u32) -> anyhow::Result<Transcript>;
}
