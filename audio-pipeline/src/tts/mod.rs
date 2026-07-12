use std::pin::Pin;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::json;
use uuid::Uuid;

use crate::config::TtsConfig;

pub mod resample;

#[derive(Clone)]
pub struct TtsClient {
    client: reqwest::Client,
    config: TtsConfig,
}

impl TtsClient {
    #[must_use]
    pub fn new(client: reqwest::Client, config: TtsConfig) -> Self {
        Self { client, config }
    }

    /// Stream TTS audio for the given text. Returns 24 kHz PCM chunks.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP request fails, the server returns a non-2xx
    /// status, or the response stream cannot be created.
    pub async fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Pin<Box<dyn Stream<Item = anyhow::Result<Bytes>> + Send>>> {
        let mut request_body = json!({
            "input": text,
            "voice": voice.unwrap_or(&self.config.voice),
            "stream": true,
            "response_format": "pcm",
        });
        if let Some(tokens) = self.config.max_new_tokens {
            request_body["max_new_tokens"] = json!(tokens);
        }
        if let Some(frames) = self.config.initial_codec_chunk_frames {
            request_body["initial_codec_chunk_frames"] = json!(frames);
        }

        let url = format!("{}/v1/audio/speech", self.config.url);
        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %url,
            body_size = request_body.to_string().len(),
            "outgoing request"
        );

        let start = std::time::Instant::now();
        let response = self
            .client
            .post(&url)
            .json(&request_body)
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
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
            anyhow::bail!("tts request failed: {status} {body}");
        }

        tracing::info!(
            %session_id, %turn_id,
            status = %status,
            duration_ms,
            "outgoing response (streaming)"
        );

        let stream = response
            .bytes_stream()
            .map(|r| r.map_err(anyhow::Error::from));
        Ok(Box::pin(stream))
    }

    /// Synthesize and collect all audio into a single buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if [`Self::synthesize`] fails or any streamed chunk
    /// returns an error.
    pub async fn synthesize_to_buffer(
        &self,
        text: &str,
        voice: Option<&str>,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Vec<u8>> {
        let mut stream = self.synthesize(text, voice, session_id, turn_id).await?;
        let mut buffer = Vec::new();
        while let Some(chunk) = stream.next().await {
            buffer.extend_from_slice(&chunk?);
        }
        Ok(buffer)
    }
}
