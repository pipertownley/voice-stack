use std::sync::Arc;

use serde::Serialize;
use tokio::sync::{mpsc, Mutex};
use tracing::{debug, error, info, instrument, trace, warn};
use uuid::Uuid;

use crate::config::SessionConfig;
use crate::speaker::SpeakerMatcher;
use crate::speaker_id::SpeakerIdClient;
use crate::upstream::{AgentResponse, SegmentInterval, SegmentResult, UpstreamSender};
use crate::vad::{Vad, VadSegment};
use crate::whisper::WhisperClient;

mod sample_buffer;

use sample_buffer::SampleBuffer;

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptEvent {
    pub speaker_label: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseEvent {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
}

#[derive(Debug, Clone)]
pub enum SessionEvent {
    Transcript(TranscriptEvent),
    Response(ResponseEvent),
    Interrupt,
    Done,
}

pub struct SessionHandle {
    pub id: Uuid,
    pub tx: mpsc::UnboundedSender<AudioEvent>,
    pub events: mpsc::UnboundedReceiver<SessionEvent>,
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

pub enum AudioEvent {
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
    ev_tx: mpsc::UnboundedSender<SessionEvent>,
    tts_playback_until: Option<std::time::Instant>,
    last_interrupt_at: Option<std::time::Instant>,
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
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        let session = Self {
            id,
            sample_rate,
            settings,
            vad,
            whisper,
            speaker_id,
            speaker_matcher,
            upstream,
            ev_tx,
            tts_playback_until: None,
            last_interrupt_at: None,
        };

        tokio::spawn(session.run(rx));

        SessionHandle { id, tx, events: ev_rx }
    }

    #[instrument(skip(self, rx), fields(session_id = %self.id))]
    async fn run(mut self, mut rx: mpsc::UnboundedReceiver<AudioEvent>) {
        info!("session started");
        let mut buffer = SampleBuffer::new(self.sample_rate, self.settings.ring_buffer_seconds);

        while let Some(event) = rx.recv().await {
            match event {
                AudioEvent::Chunk(samples) => {
                    trace!(len = samples.len(), "received audio chunk");
                    buffer.extend(&samples);
                    let chunk_len = samples.len();

                    let vad_start = std::time::Instant::now();
                    let (segments, was_speaking, now_speaking) = {
                        let vad = self.vad.clone();
                        let sample_rate = self.sample_rate;
                        tokio::task::spawn_blocking(move || {
                            let mut vad = vad.blocking_lock();
                            let was = vad.speech_ongoing();
                            let segments = vad.process(&samples, sample_rate)
                                .unwrap_or_else(|e| {
                                    warn!(error = %e, "vad processing failed");
                                    Vec::new()
                                });
                            let now = vad.speech_ongoing();
                            (segments, was, now)
                        })
                        .await
                        .unwrap_or_else(|e| {
                            warn!(error = %e, "vad processing task panicked");
                            (vec![], false, false)
                        })
                    };
                    debug!(
                        duration_ms = vad_start.elapsed().as_millis(),
                        num_samples = chunk_len,
                        num_segments = segments.len(),
                        "vad processing"
                    );

                    if !was_speaking && now_speaking && segments.is_empty() {
                        if let Some(until) = self.tts_playback_until {
                            let now = std::time::Instant::now();
                            let cool_off = until
                                .checked_sub(std::time::Duration::from_secs(2))
                                .unwrap_or(until);
                            let cooldown_ok = self.last_interrupt_at
                                .map(|t| now.duration_since(t) > std::time::Duration::from_secs(5))
                                .unwrap_or(true);
                            if cooldown_ok && now >= cool_off && now < until {
                                let _ = self.ev_tx.send(SessionEvent::Interrupt);
                                self.tts_playback_until = None;
                                self.last_interrupt_at = Some(now);
                                info!("interrupt sent — speech onset during TTS playback window");
                            }
                        }
                    }

                    let num_segments = segments.len();
                    let mut last_sent_end = 0usize;
                    for (i, segment) in segments.iter().enumerate() {
                        let is_last = i == num_segments - 1;

                        if let Some(agent_resp) = self.process_segment(&buffer, *segment).await {
                            let interrupted = self.drain_pending(&mut rx, &mut buffer).await;

                            if interrupted || (num_segments > 1 && !is_last) {
                                let _ = self.ev_tx.send(SessionEvent::Interrupt);
                                info!("interrupt sent to ws — {}",
                                    if interrupted { "new speech onset" } else { "multi-segment batch" });
                                break;
                            }

                            last_sent_end = segment.end_sample;
                            let _ = self.ev_tx.send(SessionEvent::Response(ResponseEvent {
                                text: agent_resp.text.clone(),
                                thinking: agent_resp.thinking,
                            }));
                            let duration_secs = (agent_resp.text.len() as f64 / 12.0).max(1.0);
                            self.tts_playback_until = Some(std::time::Instant::now()
                                + std::time::Duration::from_secs_f64(duration_secs + 1.0));
                            info!("response event sent to ws");
                        }
                    }

                    let truncate_point = if last_sent_end > 0 {
                        last_sent_end
                    } else if let Some(last) = segments.last() {
                        last.end_sample
                    } else {
                        0
                    };
                    if truncate_point > 0 {
                        buffer.truncate_before(truncate_point);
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
                        if let Some(agent_resp) = self.process_segment(&buffer, segment).await {
                            let _ = self.ev_tx.send(SessionEvent::Response(ResponseEvent {
                                text: agent_resp.text.clone(),
                                thinking: agent_resp.thinking,
                            }));
                            let duration_secs = (agent_resp.text.len() as f64 / 12.0).max(1.0);
                            self.tts_playback_until = Some(std::time::Instant::now()
                                + std::time::Duration::from_secs_f64(duration_secs + 1.0));
                        }
                    }
                    break;
                }
            }
        }

        info!("session ended");
    }

    /// Drain pending audio events from the channel and run VAD on them to
    /// keep the sample clock in sync. Returns true if VAD transitioned from
    /// non-speech to speech (user started a new utterance during the upstream call).
    async fn drain_pending(
        &self,
        rx: &mut mpsc::UnboundedReceiver<AudioEvent>,
        buffer: &mut SampleBuffer,
    ) -> bool {
        let mut vad_sync: Vec<Vec<i16>> = Vec::new();

        loop {
            match rx.try_recv() {
                Ok(AudioEvent::Chunk(samples)) => {
                    buffer.extend(&samples);
                    vad_sync.push(samples);
                }
                Ok(AudioEvent::Close) => {
                    break;
                }
                Err(_) => break,
            }
        }

        if vad_sync.is_empty() {
            return false;
        }

        let vad = self.vad.clone();
        let sr = self.sample_rate;
        tokio::task::spawn_blocking(move || {
            let mut v = vad.blocking_lock();
            let was_speaking = v.speech_ongoing();
            for batch in vad_sync {
                let _ = v.process(&batch, sr);
            }
            let now_speaking = v.speech_ongoing();
            !was_speaking && now_speaking
        })
        .await
        .unwrap_or(false)
    }

    #[instrument(skip(self, buffer), fields(session_id = %self.id))]
    async fn process_segment(&self, buffer: &SampleBuffer, segment: VadSegment) -> Option<AgentResponse> {
        let samples = match buffer.get_range(segment.start_sample, segment.end_sample) {
            Some(samples) => samples,
            None => {
                warn!(
                    start = segment.start_sample,
                    end = segment.end_sample,
                    "segment out of buffer range"
                );
                return None;
            }
        };

        let duration_ms = samples.len() as u64 * 1000 / self.sample_rate as u64;
        info!(
            start_sample = segment.start_sample,
            end_sample = segment.end_sample,
            duration_ms,
            "processing speech segment"
        );

        let seg_start = std::time::Instant::now();

        let asr_start = std::time::Instant::now();

        let (whisper_result, speaker_result) = tokio::join!(
            self.whisper.transcribe(&samples, self.sample_rate),
            self.speaker_id.embed(&samples),
        );
        debug!(duration_ms = asr_start.elapsed().as_millis(), "whisper+speaker-id parallel");

        let transcript = match whisper_result {
            Ok(t) => t,
            Err(e) => {
                error!(error = %e, "whisper transcription failed");
                return None;
            }
        };

        let embedding = match speaker_result {
            Ok(e) => e,
            Err(err) => {
                error!(error = %err, "speaker-id embedding failed");
                return None;
            }
        };

        let match_start = std::time::Instant::now();
        let speaker = match self.speaker_matcher.identify(&embedding).await {
            Ok(s) => s,
            Err(e) => {
                error!(error = %e, "speaker matching failed");
                return None;
            }
        };
        debug!(duration_ms = match_start.elapsed().as_millis(), "speaker matching");

        if speaker.role == crate::ai_memory::SpeakerRole::Agent {
            info!(speaker_id = %speaker.id, "dropping agent segment");
            return None;
        }

        let start_ms = segment.start_sample as u64 * 1000 / self.sample_rate as u64;
        let end_ms = segment.end_sample as u64 * 1000 / self.sample_rate as u64;

        let transcript_text = transcript.text.clone();

        let _ = self.ev_tx.send(SessionEvent::Transcript(TranscriptEvent {
            speaker_label: speaker.label.clone(),
            text: transcript_text.clone(),
        }));
        info!("transcript event sent to ws");

        let result = SegmentResult::new(
            self.id,
            SegmentInterval { start_ms, end_ms },
            transcript,
            speaker.id,
            speaker.label,
        );

        let upstream_start = std::time::Instant::now();
        let agent_resp = match self.upstream.send(result).await {
            Ok(Some(agent_resp)) => {
                debug!(duration_ms = upstream_start.elapsed().as_millis(), "upstream agent");
                info!(text = %agent_resp.text, "upstream returned response");
                Some(agent_resp)
            }
            Ok(None) => {
                debug!(duration_ms = upstream_start.elapsed().as_millis(), "upstream agent (no response)");
                info!("no agent response");
                None
            }
            Err(e) => {
                error!(error = %e, "upstream send failed");
                None
            }
        };
        debug!(
            total_ms = seg_start.elapsed().as_millis(),
            asr_ms = asr_start.elapsed().as_millis(),
            match_ms = match_start.elapsed().as_millis(),
            upstream_ms = upstream_start.elapsed().as_millis(),
            "segment processed"
        );
        agent_resp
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
