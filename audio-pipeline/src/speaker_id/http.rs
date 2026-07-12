use super::{EmbedResponse, SpeakerIdClient};
use crate::config::SpeakerIdConfig;
use uuid::Uuid;

pub struct HttpSpeakerIdClient {
    client: reqwest::Client,
    config: SpeakerIdConfig,
}

impl HttpSpeakerIdClient {
    #[must_use]
    pub fn new(client: reqwest::Client, config: SpeakerIdConfig) -> Self {
        Self { client, config }
    }

    fn samples_to_bytes(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }
}

#[async_trait::async_trait]
impl SpeakerIdClient for HttpSpeakerIdClient {
    async fn embed(
        &self,
        samples: &[i16],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Vec<f32>> {
        let pcm = Self::samples_to_bytes(samples);
        let sample_count = samples.len();

        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %self.config.url,
            body_size = pcm.len(),
            sample_count,
            "outgoing request"
        );

        let start = std::time::Instant::now();
        let response = self
            .client
            .post(&self.config.url)
            .header("Content-Type", "audio/L16;rate=16000")
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .body(pcm)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status,
                duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("speaker-id returned {status}: {body}");
        }

        let body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status,
            duration_ms,
            body_size = body.len(),
            "outgoing response"
        );

        let embed_response: EmbedResponse = serde_json::from_slice(&body)?;
        tracing::debug!(
            %session_id, %turn_id,
            embedding_dim = embed_response.embedding.len(),
            "speaker-id embedding received"
        );
        Ok(embed_response.embedding)
    }
}
