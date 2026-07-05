use std::sync::Arc;

use serde::Serialize;
use tokio::sync::{broadcast, mpsc, Mutex};
use tracing::{debug, error, info, instrument, trace, warn};
use uuid::Uuid;

use crate::ai_memory::SpeakerRole;
use crate::speaker::SpeakerMatcher;
use crate::speaker_id::SpeakerIdClient;
use crate::upstream::{SegmentResult, ToolCall, UpstreamSender};
use crate::vad::{Vad, VadSegment};
use crate::whisper::WhisperClient;

mod sample_buffer;

use sample_buffer::SampleBuffer;

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptEvent {
    pub speaker_label: Option<String>,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_id_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_match_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    Interrupt,
    Transcript(TranscriptEvent),
    AgentResponse {
        text: String,
        thinking: Option<String>,
        tool_calls: Option<Vec<ToolCall>>,
        latency_ms: Option<u64>,
        tts_first_ms: Option<u64>,
        total_ms: Option<u64>,
    },
    TtsEnded,
    TtsFirstChunk { elapsed_ms: u64 },
}

#[derive(Debug)]
pub struct SegmentWithAudio {
    pub segment: VadSegment,
    pub audio: Vec<i16>,
}

pub enum AudioEvent {
    Chunk(Vec<i16>),
    Close,
}

pub fn bytes_to_samples(bytes: Vec<u8>) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub async fn vad_task(
    mut audio_rx: mpsc::UnboundedReceiver<AudioEvent>,
    segment_tx: mpsc::UnboundedSender<SegmentWithAudio>,
    vad: Arc<Mutex<dyn Vad>>,
    sample_rate: u32,
    ring_buffer_seconds: u32,
) {
    let mut buffer = SampleBuffer::new(sample_rate, ring_buffer_seconds);

    while let Some(event) = audio_rx.recv().await {
        match event {
            AudioEvent::Chunk(samples) => {
                trace!(len = samples.len(), "vad received audio chunk");
                buffer.extend(&samples);
                let chunk_len = samples.len();

                let segments = {
                    let vad = vad.clone();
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

                debug!(
                    num_samples = chunk_len,
                    num_segments = segments.len(),
                    "vad processed chunk"
                );

                let mut last_end = 0usize;
                for segment in &segments {
                    if let Some(audio) = buffer.get_range(segment.start_sample, segment.end_sample) {
                        let _ = segment_tx.send(SegmentWithAudio {
                            segment: *segment,
                            audio: audio.to_vec(),
                        });
                        last_end = segment.end_sample;
                    }
                }

                if last_end > 0 {
                    buffer.truncate_before(last_end);
                }
            }
            AudioEvent::Close => {
                info!("vad close requested");
                let final_segment = {
                    let vad = vad.clone();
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
                if let Some(seg) = final_segment {
                    if let Some(audio) = buffer.get_range(seg.start_sample, seg.end_sample) {
                        let _ = segment_tx.send(SegmentWithAudio { segment: seg, audio: audio.to_vec() });
                    }
                }
                break;
            }
        }
    }
    info!("vad task ended");
}

#[allow(clippy::too_many_arguments)]
#[instrument(skip_all, fields(session_id = %session_id))]
pub async fn segment_processor(
    mut segment_rx: mpsc::UnboundedReceiver<SegmentWithAudio>,
    event_tx: broadcast::Sender<PipelineEvent>,
    agent_tx: mpsc::UnboundedSender<SegmentResult>,
    whisper: Arc<dyn WhisperClient>,
    speaker_id: Arc<dyn SpeakerIdClient>,
    speaker_matcher: Arc<dyn SpeakerMatcher>,
    sample_rate: u32,
    session_id: Uuid,
    min_duration_ms: u64,
) {
    while let Some(seg) = segment_rx.recv().await {
        let duration_ms = seg.audio.len() as u64 * 1000 / sample_rate as u64;
        info!(
            start_sample = seg.segment.start_sample,
            end_sample = seg.segment.end_sample,
            duration_ms,
            "processing speech segment"
        );

        let pad_len = (sample_rate as f64 * 0.2) as usize;
        let mut padded = Vec::with_capacity(pad_len * 2 + seg.audio.len());
        padded.resize(pad_len, 0i16);
        padded.extend_from_slice(&seg.audio);
        padded.resize(padded.len() + pad_len, 0i16);

        let seg_start_epoch_ms = chrono::Utc::now().timestamp_millis();
        let seg_start = std::time::Instant::now();

        let (whisper_result, speaker_result) = tokio::join!(
            async {
                let t = std::time::Instant::now();
                let r = whisper.transcribe(&padded, sample_rate).await;
                (r, t.elapsed())
            },
            async {
                let t = std::time::Instant::now();
                let r = speaker_id.embed(&seg.audio).await;
                (r, t.elapsed())
            },
        );
        let (whisper_result, asr_ms) = (whisper_result.0, whisper_result.1.as_millis() as u64);
        let (speaker_result, speaker_id_ms) = (speaker_result.0, speaker_result.1.as_millis() as u64);

        let transcript = match whisper_result {
            Ok(t) => t,
            Err(e) => {
                error!(error = %e, "whisper transcription failed");
                continue;
            }
        };

        if transcript.text.trim().is_empty() {
            debug!("skipping empty transcript");
            continue;
        }

        let embedding = match speaker_result {
            Ok(e) => e,
            Err(err) => {
                error!(error = %err, "speaker-id embedding failed");
                continue;
            }
        };

        let match_start = std::time::Instant::now();
        let speaker = match speaker_matcher.identify(&embedding).await {
            Ok(s) => s,
            Err(e) => {
                error!(error = %e, "speaker matching failed");
                continue;
            }
        };

        if speaker.role == SpeakerRole::Agent {
            info!(speaker_id = %speaker.id, "dropping agent segment (echo)");
            continue;
        }

        // Single interrupt point: confirmed user speech
        let _ = event_tx.send(PipelineEvent::Interrupt);

        // Accumulate embedding if utterance is quality
        if duration_ms >= min_duration_ms {
            let _ = speaker_matcher
                .accumulate(
                    speaker.id,
                    speaker.role,
                    speaker.label.clone(),
                    &embedding,
                    None,
                )
                .await;
        }

        let transcript_text = transcript.text.clone();
        let segment_latency_ms = seg_start.elapsed().as_millis() as u64;
        let speaker_match_ms = match_start.elapsed().as_millis() as u64;

        let _ = event_tx.send(PipelineEvent::Transcript(TranscriptEvent {
            speaker_label: speaker.label.clone(),
            text: transcript_text.clone(),
            latency_ms: Some(segment_latency_ms),
            asr_ms: Some(asr_ms),
            speaker_id_ms: Some(speaker_id_ms),
            speaker_match_ms: Some(speaker_match_ms),
        }));
        info!("transcript event sent");

        let result = SegmentResult::new(
            session_id,
            transcript,
            speaker.id,
            speaker.label,
            seg_start_epoch_ms,
        );

        if agent_tx.send(result).is_err() {
            debug!("agent channel closed, stopping segment processor");
            break;
        }

        debug!(
            total_ms = seg_start.elapsed().as_millis(),
            "segment processed"
        );
    }
    info!("segment processor ended");
}

pub async fn agent_task(
    mut agent_rx: mpsc::UnboundedReceiver<SegmentResult>,
    event_tx: broadcast::Sender<PipelineEvent>,
    upstream: Arc<dyn UpstreamSender>,
) {
    while let Some(result) = agent_rx.recv().await {
        let upstream_start = std::time::Instant::now();
        let total_from_seg_ms = (chrono::Utc::now().timestamp_millis() - result.seg_start_epoch_ms) as u64;
        match upstream.send(result).await {
            Ok(Some(response)) => {
                let latency_ms = upstream_start.elapsed().as_millis() as u64;
                debug!(duration_ms = latency_ms, "upstream agent");
                info!(text = %response.text, "upstream returned response");
                let _ = event_tx.send(PipelineEvent::AgentResponse {
                    text: response.text,
                    thinking: response.thinking,
                    tool_calls: response.tool_calls,
                    latency_ms: Some(latency_ms),
                    tts_first_ms: None,
                    total_ms: Some(total_from_seg_ms),
                });
            }
            Ok(None) => {
                debug!(duration_ms = upstream_start.elapsed().as_millis(), "upstream agent (no response)");
                info!("no agent response");
            }
            Err(e) => {
                error!(error = %e, "upstream send failed");
            }
        }
    }
    info!("agent task ended");
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::sync::{mpsc, Mutex};
    use tokio::time::timeout;
    use uuid::Uuid;

    use crate::speaker::MockSpeakerMatcher;
    use crate::speaker_id::mock::MockSpeakerIdClient;
    use crate::vad::mock::MockVad;
    use crate::whisper::mock::MockWhisperClient;

    use super::*;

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
    async fn test_pipeline_sends_agent_response_via_event_channel() {
        let sample_rate = 16000;
        let mut audio = Vec::new();
        audio.extend(silence(0.2, sample_rate));
        audio.extend(sine_wave(440.0, 1.0, sample_rate));
        audio.extend(silence(0.5, sample_rate));

        let (audio_tx, audio_rx) = mpsc::unbounded_channel();
        let (segment_tx, segment_rx) = mpsc::unbounded_channel();
        let (event_tx, _) = broadcast::channel(64);
        let (agent_tx, mut agent_rx) = mpsc::unbounded_channel();

        let whisper = Arc::new(MockWhisperClient::new("hello world"));
        let speaker_id = Arc::new(MockSpeakerIdClient::new(vec![0.1, -0.2, 0.3]));
        let speaker_matcher = Arc::new(MockSpeakerMatcher::new());
        let vad = Arc::new(Mutex::new(MockVad::new(0.5, 200, 300, sample_rate)));

        // Spawn vad task
        tokio::spawn(vad_task(
            audio_rx,
            segment_tx,
            vad.clone(),
            sample_rate,
            30,
        ));

        // Spawn segment processor
        let session_id = Uuid::new_v4();
        let event_tx_for_proc = event_tx.clone();
        tokio::spawn(segment_processor(
            segment_rx,
            event_tx_for_proc,
            agent_tx,
            whisper,
            speaker_id,
            speaker_matcher,
            sample_rate,
            session_id,
            0, // min_duration_ms: accumulate all utterances in test
        ));

        // Feed audio
        audio_tx
            .send(AudioEvent::Chunk(audio))
            .unwrap();
        audio_tx.send(AudioEvent::Close).unwrap();

        // Wait for agent result
        let result = timeout(Duration::from_secs(2), agent_rx.recv())
            .await
            .expect("timed out waiting for upstream result")
            .expect("agent channel closed");

        assert_eq!(result.transcript.text, "hello world");
        assert!(!result.speaker_id.is_nil());
    }
}
