use super::{EmbedResponse, SpeakerIdClient};
use crate::config::SpeakerIdConfig;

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
    async fn embed(&self, samples: &[i16]) -> anyhow::Result<Vec<f32>> {
        let pcm = Self::samples_to_bytes(samples);

        let response = self
            .client
            .post(&self.config.url)
            .header("Content-Type", "audio/L16;rate=16000")
            .body(pcm)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("speaker-id returned {status}: {body}");
        }

        let embed_response: EmbedResponse = response.json().await?;
        Ok(embed_response.embedding)
    }
}
