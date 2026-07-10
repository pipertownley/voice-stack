use std::sync::Arc;

use serde::Serialize;
use tokio::sync::{Mutex, broadcast, mpsc};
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

/// Bounded channel capacities for the audio pipeline.
pub const AUDIO_CHANNEL_CAPACITY: usize = 64;
pub const SEGMENT_CHANNEL_CAPACITY: usize = 32;
pub const AGENT_CHANNEL_CAPACITY: usize = 32;
pub const WS_OUT_CHANNEL_CAPACITY: usize = 128;
pub const TTS_CHANNEL_CAPACITY: usize = 32;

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
    TtsFirstChunk {
        elapsed_ms: u64,
    },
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

/// Shared context passed to the segment processor and per-segment handler.
#[derive(Clone)]
pub struct SegmentContext {
    pub event_tx: broadcast::Sender<PipelineEvent>,
    pub vad_reset_tx: mpsc::UnboundedSender<()>,
    pub whisper: Arc<dyn WhisperClient>,
    pub speaker_id: Arc<dyn SpeakerIdClient>,
    pub speaker_matcher: Arc<dyn SpeakerMatcher>,
    pub sample_rate: u32,
    pub session_id: Uuid,
    pub min_duration_ms: u64,
}

#[must_use]
pub fn bytes_to_samples(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub async fn vad_task(
    mut audio_rx: mpsc::Receiver<AudioEvent>,
    mut reset_rx: mpsc::UnboundedReceiver<()>,
    segment_tx: mpsc::Sender<SegmentWithAudio>,
    vad: Arc<Mutex<dyn Vad>>,
    sample_rate: u32,
    ring_buffer_seconds: u32,
) {
    let mut buffer = SampleBuffer::new(sample_rate, ring_buffer_seconds);

    loop {
        let event = tokio::select! {
            Some(e) = audio_rx.recv() => e,
            Some(()) = reset_rx.recv() => {
                let vad = vad.clone();
                if let Err(e) = tokio::task::spawn_blocking(move || {
                    let mut vad = vad.blocking_lock();
                    vad.reset_speech();
                })
                .await
                {
                    warn!(error = %e, "vad reset task panicked");
                }
                continue;
            }
            else => break,
        };

        match event {
            AudioEvent::Chunk(samples) => {
                trace!(len = samples.len(), "vad received audio chunk");
                buffer.extend(&samples);
                let chunk_len = samples.len();

                let segments = {
                    let vad = vad.clone();
                    tokio::task::spawn_blocking(move || {
                        let mut vad = vad.blocking_lock();
                        vad.process(&samples, sample_rate).unwrap_or_else(|e| {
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
                    if let Some(audio) = buffer.get_range(segment.start_sample, segment.end_sample)
                    {
                        if segment_tx
                            .send(SegmentWithAudio {
                                segment: *segment,
                                audio: audio.to_vec(),
                            })
                            .await
                            .is_err()
                        {
                            break;
                        }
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
                        let _ = segment_tx
                            .send(SegmentWithAudio {
                                segment: seg,
                                audio: audio.to_vec(),
                            })
                            .await;
                    }
                }
                break;
            }
        }
    }
    info!("vad task ended");
}

#[instrument(skip_all, fields(session_id = %ctx.session_id))]
pub async fn segment_processor(
    mut segment_rx: mpsc::Receiver<SegmentWithAudio>,
    agent_tx: mpsc::Sender<SegmentResult>,
    ctx: SegmentContext,
) {
    while let Some(seg) = segment_rx.recv().await {
        if let Some(result) = process_one_segment(seg, &ctx).await {
            if agent_tx.send(result).await.is_err() {
                debug!("agent channel closed, stopping segment processor");
                break;
            }
        }
    }
    info!("segment processor ended");
}

/// Pad a segment with 200 ms of silence on each side for Whisper.
fn pad_segment_audio(audio: &[i16], sample_rate: u32) -> Vec<i16> {
    let pad_len = usize::try_from(u64::from(sample_rate) * 2 / 10).unwrap_or(usize::MAX);
    let mut padded = Vec::with_capacity(pad_len * 2 + audio.len());
    padded.resize(pad_len, 0i16);
    padded.extend_from_slice(audio);
    padded.resize(padded.len() + pad_len, 0i16);
    padded
}

/// Process a single VAD segment through transcription, speaker identification,
/// and enrichment, emitting pipeline events along the way.
///
/// Returns `None` when the segment should be skipped or an error occurs.
async fn process_one_segment(seg: SegmentWithAudio, ctx: &SegmentContext) -> Option<SegmentResult> {
    let duration_ms = u64::try_from(seg.audio.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(1000)
        / u64::from(ctx.sample_rate);
    info!(
        start_sample = seg.segment.start_sample,
        end_sample = seg.segment.end_sample,
        duration_ms,
        "processing speech segment"
    );

    let padded = pad_segment_audio(&seg.audio, ctx.sample_rate);
    let seg_start_epoch_ms = chrono::Utc::now().timestamp_millis();
    let seg_start = std::time::Instant::now();

    let (whisper_result, speaker_result) = tokio::join!(
        async {
            let t = std::time::Instant::now();
            let r = ctx.whisper.transcribe(&padded, ctx.sample_rate).await;
            (r, t.elapsed())
        },
        async {
            let t = std::time::Instant::now();
            let r = ctx.speaker_id.embed(&seg.audio).await;
            (r, t.elapsed())
        },
    );
    let (whisper_result, asr_ms) = (whisper_result.0, duration_ms_from(whisper_result.1));
    let (speaker_result, speaker_id_ms) = (speaker_result.0, duration_ms_from(speaker_result.1));

    let transcript = match whisper_result {
        Ok(t) => t,
        Err(e) => {
            error!(error = %e, "whisper transcription failed");
            return None;
        }
    };

    if transcript.text.trim().is_empty() {
        debug!("skipping empty transcript");
        return None;
    }

    let embedding = match speaker_result {
        Ok(e) => e,
        Err(err) => {
            error!(error = %err, "speaker-id embedding failed");
            return None;
        }
    };

    let match_start = std::time::Instant::now();
    let speaker = match ctx.speaker_matcher.identify(&embedding).await {
        Ok(s) => s,
        Err(e) => {
            error!(error = %e, "speaker matching failed");
            return None;
        }
    };

    if speaker.role == SpeakerRole::Agent {
        info!(speaker_id = %speaker.id, "dropping agent segment (echo)");
        return None;
    }

    // Single interrupt point: confirmed user speech
    let _ = ctx.event_tx.send(PipelineEvent::Interrupt);
    let _ = ctx.vad_reset_tx.send(());

    // Accumulate embedding if utterance is quality
    if duration_ms >= ctx.min_duration_ms {
        let _ = ctx
            .speaker_matcher
            .accumulate(
                speaker.id,
                speaker.role,
                speaker.label.clone(),
                &embedding,
                None,
            )
            .await;
    }

    let segment_latency_ms = duration_ms_from(seg_start.elapsed());
    let speaker_match_ms = duration_ms_from(match_start.elapsed());

    let _ = ctx
        .event_tx
        .send(PipelineEvent::Transcript(TranscriptEvent {
            speaker_label: speaker.label.clone(),
            text: transcript.text.clone(),
            latency_ms: Some(segment_latency_ms),
            asr_ms: Some(asr_ms),
            speaker_id_ms: Some(speaker_id_ms),
            speaker_match_ms: Some(speaker_match_ms),
        }));
    info!("transcript event sent");

    debug!(
        total_ms = duration_ms_from(seg_start.elapsed()),
        "segment processed"
    );

    Some(SegmentResult::new(
        ctx.session_id,
        transcript,
        speaker.id,
        speaker.label,
        seg_start_epoch_ms,
        seg_start,
    ))
}

/// Convert a [`std::time::Duration`] to whole milliseconds, capping at `u64::MAX`.
fn duration_ms_from(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

pub async fn agent_task(
    mut agent_rx: mpsc::Receiver<SegmentResult>,
    event_tx: broadcast::Sender<PipelineEvent>,
    upstream: Arc<dyn UpstreamSender>,
) {
    while let Some(result) = agent_rx.recv().await {
        let seg_start = result.seg_start;
        let upstream_start = std::time::Instant::now();
        match upstream.send(result).await {
            Ok(Some(response)) => {
                let latency_ms = duration_ms_from(upstream_start.elapsed());
                let total_from_seg_ms = duration_ms_from(seg_start.elapsed());
                debug!(latency_ms, total_from_seg_ms, "agent response timing");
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
                debug!(
                    duration_ms = duration_ms_from(upstream_start.elapsed()),
                    "upstream agent (no response)"
                );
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

    use tokio::sync::{Mutex, mpsc};
    use tokio::time::timeout;
    use uuid::Uuid;

    use crate::speaker::MockSpeakerMatcher;
    use crate::speaker_id::mock::MockSpeakerIdClient;
    use crate::vad::mock::MockVad;
    use crate::whisper::mock::MockWhisperClient;

    use super::*;

    fn square_wave(freq_hz: u32, duration_ms: u32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
            * usize::try_from(sample_rate).unwrap_or(usize::MAX))
            / 1000;
        let period = (usize::try_from(sample_rate).unwrap_or(usize::MAX)
            / usize::try_from(freq_hz).unwrap_or(usize::MAX))
        .max(1);
        let half_period = (period / 2).max(1);
        (0..num_samples)
            .map(|i| {
                if (i / half_period) % 2 == 0 {
                    10000
                } else {
                    -10000
                }
            })
            .collect()
    }

    fn silence(duration_ms: u32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
            * usize::try_from(sample_rate).unwrap_or(usize::MAX))
            / 1000;
        vec![0i16; num_samples]
    }

    #[tokio::test]
    async fn test_pipeline_sends_agent_response_via_event_channel() {
        let sample_rate = 16000;
        let mut audio = Vec::new();
        audio.extend(silence(200, sample_rate));
        audio.extend(square_wave(440, 1000, sample_rate));
        audio.extend(silence(500, sample_rate));

        let (audio_tx, audio_rx) = mpsc::channel::<AudioEvent>(AUDIO_CHANNEL_CAPACITY);
        let (segment_tx, segment_rx) = mpsc::channel::<SegmentWithAudio>(SEGMENT_CHANNEL_CAPACITY);
        let (event_tx, _) = broadcast::channel(64);
        let (agent_tx, mut agent_rx) = mpsc::channel::<SegmentResult>(AGENT_CHANNEL_CAPACITY);

        let whisper = Arc::new(MockWhisperClient::new("hello world"));
        let speaker_id = Arc::new(MockSpeakerIdClient::new(vec![0.1, -0.2, 0.3]));
        let speaker_matcher = Arc::new(MockSpeakerMatcher::new());
        let vad = Arc::new(Mutex::new(MockVad::new(0.5, 200, 300, sample_rate)));

        // Spawn vad task
        let (_vad_reset_tx, vad_reset_rx) = mpsc::unbounded_channel();
        tokio::spawn(vad_task(
            audio_rx,
            vad_reset_rx,
            segment_tx,
            vad.clone(),
            sample_rate,
            30,
        ));

        // Spawn segment processor
        let session_id = Uuid::new_v4();
        let event_tx_for_proc = event_tx.clone();
        let (vad_reset_tx, _vad_reset_rx) = mpsc::unbounded_channel();
        tokio::spawn(segment_processor(
            segment_rx,
            agent_tx,
            SegmentContext {
                event_tx: event_tx_for_proc,
                vad_reset_tx,
                whisper,
                speaker_id,
                speaker_matcher,
                sample_rate,
                session_id,
                min_duration_ms: 0, // accumulate all utterances in test
            },
        ));

        // Feed audio
        audio_tx.send(AudioEvent::Chunk(audio)).await.unwrap();
        audio_tx.send(AudioEvent::Close).await.unwrap();

        // Wait for agent result
        let result = timeout(Duration::from_secs(2), agent_rx.recv())
            .await
            .expect("timed out waiting for upstream result")
            .expect("agent channel closed");

        assert_eq!(result.transcript.text, "hello world");
        assert!(!result.speaker_id.is_nil());
    }
}
