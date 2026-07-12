use uuid::Uuid;

use super::SpeakerIdClient;

/// A mock speaker-id client that returns a fixed embedding.
pub struct MockSpeakerIdClient {
    embedding: Vec<f32>,
}

impl MockSpeakerIdClient {
    #[must_use]
    pub fn new(embedding: Vec<f32>) -> Self {
        Self { embedding }
    }
}

#[async_trait::async_trait]
impl SpeakerIdClient for MockSpeakerIdClient {
    async fn embed(
        &self,
        _samples: &[i16],
        _session_id: Uuid,
        _turn_id: Uuid,
    ) -> anyhow::Result<Vec<f32>> {
        Ok(self.embedding.clone())
    }
}
