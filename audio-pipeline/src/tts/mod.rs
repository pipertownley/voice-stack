use std::pin::Pin;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::json;

use crate::config::TtsConfig;

pub mod resample;

pub struct TtsClient {
    client: reqwest::Client,
    config: TtsConfig,
}

impl TtsClient {
    pub fn new(client: reqwest::Client, config: TtsConfig) -> Self {
        Self { client, config }
    }

    /// Stream TTS audio for the given text. Returns 24 kHz PCM chunks.
    pub async fn synthesize(
        &self,
        text: &str,
    ) -> anyhow::Result<Pin<Box<dyn Stream<Item = anyhow::Result<Bytes>> + Send>>> {
        let request_body = json!({
            "model": "mistralai/Voxtral-4B-TTS-2603",
            "input": text,
            "voice": self.config.voice,
            "language": self.config.language,
            "stream": true,
            "response_format": "pcm",
        });

        let response = self
            .client
            .post(format!("{}/v1/audio/speech", self.config.url))
            .json(&request_body)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("tts request failed: {status} {body}");
        }

        let stream = response.bytes_stream().map(|r| r.map_err(anyhow::Error::from));
        Ok(Box::pin(stream))
    }

    /// Synthesize and collect all audio into a single buffer.
    pub async fn synthesize_to_buffer(&self, text: &str) -> anyhow::Result<Vec<u8>> {
        let mut stream = self.synthesize(text).await?;
        let mut buffer = Vec::new();
        while let Some(chunk) = stream.next().await {
            buffer.extend_from_slice(&chunk?);
        }
        Ok(buffer)
    }
}
