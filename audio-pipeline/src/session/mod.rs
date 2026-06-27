use std::sync::Arc;

use tokio::sync::{mpsc, Mutex};
use tracing::{error, info, instrument, trace, warn};
use uuid::Uuid;

use crate::config::SessionConfig;
use crate::speaker::SpeakerMatcher;
use crate::speaker_id::SpeakerIdClient;
use crate::upstream::{SegmentInterval, SegmentResult, UpstreamSender};
use crate::vad::{Vad, VadSegment};
use crate::whisper::WhisperClient;

mod sample_buffer;

use sample_buffer::SampleBuffer;

pub struct SessionHandle {
    id: Uuid,
    tx: mpsc::UnboundedSender<AudioEvent>,
}

impl SessionHandle {
    pub fn id(&self) -> Uuid {
        self.id
    }

    /// Send a chunk of raw 16-bit PCM bytes to the session pipeline.
    pub fn send_pcm(&self, bytes: Vec<u8>) -> anyhow::Result<()> {
        let samples = bytes_to_samples(bytes);
        self.tx
            .send(AudioEvent::Chunk(samples))
            .map_err(|_| anyhow::anyhow!("session task has exited"))?;
        Ok(())
    }

    /// Signal the session to close gracefully.
    pub fn close(&self) {
        let _ = self.tx.send(AudioEvent::Close);
    }
}

enum AudioEvent {
    Chunk(Vec<i16>),
    Close,
}

pub struct Session {
    id: Uuid,
    sample_rate: u32,
    settings: SessionConfig,
    vad: Arc<Mutex<dyn Vad>>,
    whisper: Arc<dyn WhisperClient>,
    speaker_id: Arc<dyn SpeakerIdClient>,
    speaker_matcher: Arc<dyn SpeakerMatcher>,
    upstream: Arc<dyn UpstreamSender>,
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        id: Uuid,
        sample_rate: u32,
        settings: SessionConfig,
        vad: Arc<Mutex<dyn Vad>>,
        whisper: Arc<dyn WhisperClient>,
        speaker_id: Arc<dyn SpeakerIdClient>,
    speaker_matcher: Arc<dyn SpeakerMatcher>,
        upstream: Arc<dyn UpstreamSender>,
    ) -> SessionHandle {
        let (tx, rx) = mpsc::unbounded_channel();
        let session = Self {
            id,
            sample_rate,
            settings,
            vad,
            whisper,
            speaker_id,
            speaker_matcher,
            upstream,
        };

        tokio::spawn(session.run(rx));

        SessionHandle { id, tx }
    }

    #[instrument(skip(self, rx), fields(session_id = %self.id))]
    async fn run(self, mut rx: mpsc::UnboundedReceiver<AudioEvent>) {
        info!("session started");
        let mut buffer = SampleBuffer::new(self.sample_rate, self.settings.ring_buffer_seconds);

        while let Some(event) = rx.recv().await {
            match event {
                AudioEvent::Chunk(samples) => {
                    trace!(len = samples.len(), "received audio chunk");
                    buffer.extend(&samples);

                    let segments = {
                        let vad = self.vad.clone();
                        let sample_rate = self.sample_rate;
                        tokio::task::spawn_blocking(move || {
                            let mut vad = vad.blocking_lock();
                            vad.process(&samples, sample_rate)
                                .unwrap_or_else(|e| {
                                    warn!(error = %e, "vad processing failed");
                                    Vec::new()
                                })
                        })
                        .await
                        .unwrap_or_else(|e| {
                            warn!(error = %e, "vad processing task panicked");
                            Vec::new()
                        })
                    };

                    let mut last_end = 0usize;
                    for segment in segments {
                        last_end = segment.end_sample;
                        self.process_segment(&buffer, segment).await;
                    }

                    if last_end > 0 {
                        buffer.truncate_before(last_end);
                    }
                }
                AudioEvent::Close => {
                    info!("session close requested");
                    let final_segment = {
                        let vad = self.vad.clone();
                        tokio::task::spawn_blocking(move || {
                            let mut vad = vad.blocking_lock();
                            vad.flush()
                        })
                        .await
                        .unwrap_or_else(|e| {
                            warn!(error = %e, "vad flush task panicked");
                            None
                        })
                    };
                    if let Some(segment) = final_segment {
                        self.process_segment(&buffer, segment).await;
                    }
                    break;
                }
            }
        }

        info!("session ended");
    }

    #[instrument(skip(self, buffer), fields(session_id = %self.id))]
    async fn process_segment(&self, buffer: &SampleBuffer, segment: VadSegment) {
        let samples = match buffer.get_range(segment.start_sample, segment.end_sample) {
            Some(samples) => samples,
            None => {
                warn!(
                    start = segment.start_sample,
                    end = segment.end_sample,
                    "segment out of buffer range"
                );
                return;
            }
        };

        let duration_ms = samples.len() as u64 * 1000 / self.sample_rate as u64;
        info!(
            start_sample = segment.start_sample,
            end_sample = segment.end_sample,
            duration_ms,
            "processing speech segment"
        );

        let (whisper_result, speaker_result) = tokio::join!(
            self.whisper.transcribe(samples, self.sample_rate),
            self.speaker_id.embed(samples),
        );

        let transcript = match whisper_result {
            Ok(t) => t,
            Err(e) => {
                error!(error = %e, "whisper transcription failed");
                return;
            }
        };

        let embedding = match speaker_result {
            Ok(e) => e,
            Err(err) => {
                error!(error = %err, "speaker-id embedding failed");
                return;
            }
        };

        let speaker = match self.speaker_matcher.identify(&embedding).await {
            Ok(s) => s,
            Err(e) => {
                error!(error = %e, "speaker matching failed");
                return;
            }
        };

        if speaker.role == crate::ai_memory::SpeakerRole::Agent {
            info!(speaker_id = %speaker.id, "dropping agent segment");
            return;
        }

        let start_ms = segment.start_sample as u64 * 1000 / self.sample_rate as u64;
        let end_ms = segment.end_sample as u64 * 1000 / self.sample_rate as u64;

        let result = SegmentResult::new(
            self.id,
            SegmentInterval { start_ms, end_ms },
            transcript,
            speaker.id,
        );

        if let Err(e) = self.upstream.send(result).await {
            error!(error = %e, "upstream send failed");
        }
    }
}

fn bytes_to_samples(bytes: Vec<u8>) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::sync::{mpsc, Mutex};
    use tokio::time::timeout;
    use uuid::Uuid;

    use crate::config::SessionConfig;
    use crate::session::Session;
    use crate::speaker::MockSpeakerMatcher;
    use crate::speaker_id::mock::MockSpeakerIdClient;
    use crate::upstream::mock::MockUpstreamSender;
    use crate::vad::mock::MockVad;
    use crate::whisper::mock::MockWhisperClient;

    fn sine_wave(freq: f32, duration_secs: f32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        (0..num_samples)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                let sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 10000.0;
                sample as i16
            })
            .collect()
    }

    fn silence(duration_secs: f32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        vec![0i16; num_samples]
    }

    #[tokio::test]
    async fn test_session_pipeline_sends_combined_result_upstream() {
        let sample_rate = 16000;
        let mut audio = Vec::new();
        audio.extend(silence(0.2, sample_rate));
        audio.extend(sine_wave(440.0, 1.0, sample_rate));
        audio.extend(silence(0.5, sample_rate));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let upstream = Arc::new(MockUpstreamSender::with_sender(tx));
        let whisper = Arc::new(MockWhisperClient::new("hello world"));
        let speaker_id = Arc::new(MockSpeakerIdClient::new(vec![0.1, -0.2, 0.3]));
        let speaker_matcher = Arc::new(MockSpeakerMatcher::new());
        let vad = Arc::new(Mutex::new(MockVad::new(500.0, 200, 300, sample_rate)));

        let handle = Session::spawn(
            Uuid::new_v4(),
            sample_rate,
            SessionConfig::default(),
            vad,
            whisper,
            speaker_id,
            speaker_matcher,
            upstream,
        );

        let bytes: Vec<u8> = audio
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        handle.send_pcm(bytes).unwrap();

        let result = timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("timed out waiting for upstream result")
            .expect("upstream channel closed");

        assert_eq!(result.transcript.text, "hello world");
        assert!(!result.speaker_id.is_nil());

        handle.close();
    }
}
