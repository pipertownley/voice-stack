use serde::Deserialize;

pub mod http;
pub mod mock;

#[derive(Debug, Deserialize)]
pub struct EmbedResponse {
    pub embedding: Vec<f32>,
}

#[async_trait::async_trait]
pub trait SpeakerIdClient: Send + Sync {
    /// Extract a speaker embedding from a segment of 16-bit PCM audio.
    async fn embed(&self, samples: &[i16]) -> anyhow::Result<Vec<f32>>;
}
