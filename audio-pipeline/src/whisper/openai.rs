use std::io::Cursor;

use hound::{WavSpec, WavWriter};
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use uuid::Uuid;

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
    async fn transcribe(
        &self,
        samples: &[i16],
        sample_rate: u32,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Transcript> {
        let wav = Self::encode_wav(samples, sample_rate)?;
        let part = Part::bytes(wav.clone())
            .file_name("segment.wav")
            .mime_str("audio/wav")?;

        let mut form = Form::new()
            .text("model", self.config.model.clone())
            .text("response_format", "verbose_json")
            .part("file", part);

        if let Some(lang) = &self.config.language {
            form = form.text("language", lang.clone());
        }

        if self.config.without_timestamps {
            form = form.text("without_timestamps", "true");
        }

        let url = format!("{}/audio/transcriptions", self.config.url);
        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %url,
            body_size = wav.len(),
            sample_count = samples.len(),
            "outgoing request"
        );

        let start = std::time::Instant::now();
        let mut request = self
            .client
            .post(&url)
            .multipart(form)
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string())
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms));

        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }

        let response = request.send().await?;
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
            anyhow::bail!("whisper returned {status}: {body}");
        }

        let body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status,
            duration_ms,
            body_size = body.len(),
            "outgoing response"
        );

        let verbose: VerboseTranscriptionResponse = serde_json::from_slice(&body)?;
        tracing::debug!(
            %session_id, %turn_id,
            text = %verbose.text,
            "whisper transcript received"
        );
        let metrics = SegmentMetrics::from_segments(&verbose.segments);

        if should_reject(&metrics, &self.config) {
            tracing::debug!(
                %session_id, %turn_id,
                text = %verbose.text,
                ?metrics,
                "whisper segment rejected by confidence thresholds"
            );
            return Ok(Transcript {
                text: String::new(),
                no_speech_prob: metrics.no_speech_prob,
                avg_logprob: metrics.avg_logprob,
                compression_ratio: metrics.compression_ratio,
            });
        }

        Ok(Transcript {
            text: verbose.text,
            no_speech_prob: metrics.no_speech_prob,
            avg_logprob: metrics.avg_logprob,
            compression_ratio: metrics.compression_ratio,
        })
    }
}

#[derive(Debug, Deserialize)]
struct VerboseTranscriptionResponse {
    text: String,
    segments: Vec<Segment>,
}

#[derive(Debug, Deserialize)]
struct Segment {
    no_speech_prob: f32,
    avg_logprob: f32,
    compression_ratio: f32,
}

#[derive(Debug)]
struct SegmentMetrics {
    no_speech_prob: Option<f32>,
    avg_logprob: Option<f32>,
    compression_ratio: Option<f32>,
}

impl SegmentMetrics {
    fn from_segments(segments: &[Segment]) -> Self {
        if segments.is_empty() {
            return Self {
                no_speech_prob: None,
                avg_logprob: None,
                compression_ratio: None,
            };
        }

        let mut max_no_speech = segments[0].no_speech_prob;
        let mut min_avg_logprob = segments[0].avg_logprob;
        let mut max_compression = segments[0].compression_ratio;

        for segment in &segments[1..] {
            if segment.no_speech_prob > max_no_speech {
                max_no_speech = segment.no_speech_prob;
            }
            if segment.avg_logprob < min_avg_logprob {
                min_avg_logprob = segment.avg_logprob;
            }
            if segment.compression_ratio > max_compression {
                max_compression = segment.compression_ratio;
            }
        }

        Self {
            no_speech_prob: Some(max_no_speech),
            avg_logprob: Some(min_avg_logprob),
            compression_ratio: Some(max_compression),
        }
    }
}

fn should_reject(metrics: &SegmentMetrics, config: &WhisperConfig) -> bool {
    if let Some(prob) = metrics.no_speech_prob {
        if prob > config.no_speech_prob_threshold {
            return true;
        }
    }

    if let Some(logprob) = metrics.avg_logprob {
        if logprob < config.avg_logprob_threshold {
            return true;
        }
    }

    if let Some(ratio) = metrics.compression_ratio {
        if ratio > config.compression_ratio_threshold {
            return true;
        }
    }

    false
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
