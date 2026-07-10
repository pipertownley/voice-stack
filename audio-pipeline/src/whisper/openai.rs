use std::io::Cursor;

use hound::{WavSpec, WavWriter};
use reqwest::multipart::{Form, Part};
use serde::Deserialize;

use super::{Transcript, WhisperClient};
use crate::config::WhisperConfig;

pub struct OpenAiWhisperClient {
    client: reqwest::Client,
    config: WhisperConfig,
}

impl OpenAiWhisperClient {
    #[must_use]
    pub fn new(client: reqwest::Client, config: WhisperConfig) -> Self {
        Self { client, config }
    }

    fn encode_wav(samples: &[i16], sample_rate: u32) -> anyhow::Result<Vec<u8>> {
        let spec = WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(&mut buf, spec)?;
        for sample in samples {
            writer.write_sample(*sample)?;
        }
        writer.finalize()?;
        Ok(buf.into_inner())
    }
}

#[async_trait::async_trait]
impl WhisperClient for OpenAiWhisperClient {
    async fn transcribe(&self, samples: &[i16], sample_rate: u32) -> anyhow::Result<Transcript> {
        let wav = Self::encode_wav(samples, sample_rate)?;
        let part = Part::bytes(wav)
            .file_name("segment.wav")
            .mime_str("audio/wav")?;

        let mut form = Form::new()
            .text("model", self.config.model.clone())
            .text("response_format", "verbose_json")
            .part("file", part);

        if let Some(lang) = &self.config.language {
            form = form.text("language", lang.clone());
        }

        let mut request = self
            .client
            .post(format!("{}/audio/transcriptions", self.config.url))
            .multipart(form)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms));

        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }

        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("whisper returned {status}: {body}");
        }

        let verbose: VerboseTranscriptionResponse = response.json().await?;
        Ok(Transcript { text: verbose.text })
    }
}

#[derive(Debug, Deserialize)]
struct VerboseTranscriptionResponse {
    text: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_wav_produces_valid_header() {
        let samples: Vec<i16> = (0..16000)
            .map(|i| i16::try_from(i % 256).unwrap_or(0) - 128)
            .collect();
        let wav = OpenAiWhisperClient::encode_wav(&samples, 16000).unwrap();
        assert!(&wav[0..4] == b"RIFF");
        assert!(&wav[8..12] == b"WAVE");
        assert!(wav.len() > 44);
    }

    #[test]
    fn test_encode_wav_empty() {
        let samples: Vec<i16> = vec![];
        let wav = OpenAiWhisperClient::encode_wav(&samples, 24000).unwrap();
        assert!(&wav[0..4] == b"RIFF");
    }

    #[test]
    fn test_encode_wav_sample_rate_preserved() {
        let samples: Vec<i16> = vec![0i16; 16000];
        let wav = OpenAiWhisperClient::encode_wav(&samples, 44100).unwrap();
        let sample_rate = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
        assert_eq!(sample_rate, 44100);
    }
}
