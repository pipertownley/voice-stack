use std::io::Cursor;

use hound::{WavSpec, WavWriter};
use reqwest::multipart::{Form, Part};
use serde::Deserialize;

use super::{Transcript, WhisperClient, Word};
use crate::config::WhisperConfig;

pub struct OpenAiWhisperClient {
    client: reqwest::Client,
    config: WhisperConfig,
}

impl OpenAiWhisperClient {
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
            .text("timestamp_granularities[]", "word")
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
        Ok(verbose.into_transcript())
    }
}

#[derive(Debug, Deserialize)]
struct VerboseTranscriptionResponse {
    text: String,
    language: Option<String>,
    words: Option<Vec<OpenAiWord>>,
}

#[derive(Debug, Deserialize)]
struct OpenAiWord {
    word: String,
    start: f64,
    end: f64,
}

impl VerboseTranscriptionResponse {
    fn into_transcript(self) -> Transcript {
        let words = self
            .words
            .unwrap_or_default()
            .into_iter()
            .map(|w| Word {
                text: w.word,
                start_ms: (w.start * 1000.0) as u64,
                end_ms: (w.end * 1000.0) as u64,
            })
            .collect();

        Transcript {
            text: self.text,
            words,
            language: self.language,
        }
    }
}
