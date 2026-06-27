use super::{Transcript, WhisperClient, Word};

/// A mock Whisper client that returns a fixed transcript.
pub struct MockWhisperClient {
    transcript: Transcript,
}

impl MockWhisperClient {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            transcript: Transcript {
                text: text.into(),
                words: Vec::new(),
                language: Some("en".into()),
            },
        }
    }

    pub fn with_words(mut self, words: Vec<Word>) -> Self {
        self.transcript.words = words;
        self
    }
}

#[async_trait::async_trait]
impl WhisperClient for MockWhisperClient {
    async fn transcribe(&self, _samples: &[i16], _sample_rate: u32) -> anyhow::Result<Transcript> {
        Ok(self.transcript.clone())
    }
}
