use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::extract::ws::{Message, Utf8Bytes};
use serde::Serialize;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, instrument, trace, warn};
use uuid::Uuid;

use crate::actors::agent::{AgentActorHandle, AgentJob};
use crate::actors::asr::{AsrActorHandle, AsrJob};
use crate::actors::speaker_id::{SpeakerIdActorHandle, SpeakerIdJob};
use crate::actors::tts::{TtsActorHandle, TtsJob, TtsStreamJob};
use crate::actors::vad::VadActorHandle;
use crate::agent_profile::AgentProfile;
use crate::config::Settings;
use crate::memory::MemoryClient;
use crate::speaker_id::SpeakerMatch;
use crate::upstream::{AgentResponse, SegmentResult, ToolCall};
use crate::vad::VadSegment;
use crate::whisper::Transcript;

pub mod chunker;
pub mod sample_buffer;

pub use chunker::SentenceChunker;
pub use sample_buffer::SampleBuffer;

/// Number of sentence chunks that may queue between the session loop and the
/// streaming TTS task before deltas apply backpressure.
const SPEECH_PIPE_CAPACITY: usize = 64;

/// Live text→TTS pipe for the current streamed agent turn. Dropping `tx`
/// closes the sentence channel, which lets the TTS task finish and emit `End`.
struct SpeechPipe {
    generation: u64,
    tx: mpsc::Sender<String>,
    chunker: SentenceChunker,
}

pub const AUDIO_IN_CAPACITY: usize = 64;
pub const SEGMENT_CAPACITY: usize = 32;
pub const EVENTS_CAPACITY: usize = 128;
pub const AUDIO_OUT_CAPACITY: usize = 128;
pub const TTS_OUT_CAPACITY: usize = 128;

/// Output messages produced by the TTS task for a single session.
/// Routed through a dedicated per-session queue so audio does not compete
/// with control events in the session event loop.
#[derive(Debug)]
pub enum TtsOutput {
    Start { generation: u64, sample_rate: u32 },
    FirstByte { generation: u64, elapsed_ms: u128 },
    Audio { generation: u64, bytes: Vec<u8> },
    End { generation: u64 },
}

impl TtsOutput {
    fn generation(&self) -> u64 {
        match self {
            Self::Start { generation, .. }
            | Self::FirstByte { generation, .. }
            | Self::Audio { generation, .. }
            | Self::End { generation } => *generation,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptEvent {
    pub speaker_label: Option<String>,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_ms: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_id_ms: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_match_ms: Option<u128>,
}

#[derive(Debug, Clone, Serialize)]
struct UserTranscriptEvent {
    #[serde(rename = "type")]
    typ: &'static str,
    #[serde(flatten)]
    inner: TranscriptEvent,
}

#[derive(Debug, Clone, Serialize)]
struct AgentResponseEvent {
    #[serde(rename = "type")]
    typ: &'static str,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    latency_ms: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_ms: Option<u128>,
}

/// Events consumed by the per-session orchestrator. Produced by the WebSocket
/// reader and by every shared actor.
#[derive(Debug)]
pub enum SessionEvent {
    Audio(Vec<i16>),
    Pause,
    Resume,
    Close,
    Segment { segment: VadSegment, audio: Arc<[i16]> },
    AsrResult {
        session_id: Uuid,
        segment_generation: u64,
        transcript: Transcript,
        latency_ms: u128,
    },
    SpeakerMatch {
        session_id: Uuid,
        segment_generation: u64,
        speaker: SpeakerMatch,
        latency_ms: u128,
    },
    SetAgentConfig {
        thinking_enabled: Option<bool>,
        reasoning_effort: Option<String>,
    },
    AgentDelta {
        session_id: Uuid,
        generation: u64,
        text: String,
    },
    AgentResponse {
        session_id: Uuid,
        generation: u64,
        response: AgentResponse,
        latency_ms: u128,
        total_ms: u128,
    },
    Error {
        session_id: Uuid,
        source: &'static str,
        message: String,
    },
}

#[must_use]
pub fn bytes_to_samples(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub struct SessionActorDeps {
    pub settings: Settings,
    pub vad: VadActorHandle,
    pub asr: AsrActorHandle,
    pub speaker_id: SpeakerIdActorHandle,
    pub memory: std::sync::Arc<MemoryClient>,
    pub agent: AgentActorHandle,
    pub tts: TtsActorHandle,
    pub agent_profile: Option<AgentProfile>,
}

pub struct SessionActor;

impl SessionActor {
    #[must_use]
    pub fn spawn(
        session_id: Uuid,
        ws_out_tx: mpsc::Sender<Message>,
        deps: SessionActorDeps,
    ) -> (mpsc::Sender<SessionEvent>, tokio::task::JoinHandle<()>) {
        let (events_tx, events_rx) = mpsc::channel(EVENTS_CAPACITY);
        let (tts_out_tx, tts_out_rx) = mpsc::channel(TTS_OUT_CAPACITY);
        let tts_generation = Arc::new(AtomicU64::new(0));

        tokio::spawn(tts_forwarder(
            tts_out_rx,
            ws_out_tx.clone(),
            tts_generation.clone(),
        ));

        let handle = tokio::spawn(run(
            session_id,
            ws_out_tx,
            events_rx,
            events_tx.clone(),
            deps,
            tts_out_tx,
            tts_generation,
        ));

        (events_tx, handle)
    }
}

async fn send_init_error(ws_out_tx: &mpsc::Sender<Message>, message: String) {
    let payload = json!({"type": "error", "source": "vad", "message": message}).to_string();
    let _ = ws_out_tx.send(Message::Text(Utf8Bytes::from(payload))).await;
}

async fn tts_forwarder(
    mut rx: mpsc::Receiver<TtsOutput>,
    ws_out_tx: mpsc::Sender<Message>,
    tts_generation: Arc<AtomicU64>,
) {
    while let Some(msg) = rx.recv().await {
        let msg_generation = msg.generation();
        let current = tts_generation.load(Ordering::SeqCst);
        if msg_generation != current {
            debug!(msg_generation, current, "dropping stale tts output");
            continue;
        }

        let ws_msg = match msg {
            TtsOutput::Start { generation, sample_rate } => {
                let payload = json!({"type": "tts_start", "sample_rate": sample_rate, "gen": generation}).to_string();
                Message::Text(Utf8Bytes::from(payload))
            }
            TtsOutput::FirstByte { generation, elapsed_ms } => {
                let payload = json!({"type": "tts_first_byte", "elapsed_ms": elapsed_ms, "gen": generation}).to_string();
                Message::Text(Utf8Bytes::from(payload))
            }
            TtsOutput::Audio { bytes, .. } => Message::Binary(bytes.into()),
            TtsOutput::End { generation } => {
                let payload = json!({"type": "tts_end", "gen": generation}).to_string();
                Message::Text(Utf8Bytes::from(payload))
            }
        };

        let Ok(permit) = ws_out_tx.reserve().await else {
            break;
        };
        let current = tts_generation.load(Ordering::SeqCst);
        if msg_generation != current {
            debug!(msg_generation, current, "dropping stale tts output after reserve");
            drop(permit);
            continue;
        }
        permit.send(ws_msg);
        let after = tts_generation.load(Ordering::SeqCst);
        if after != current {
            trace!(msg_generation, before = current, after, "tts generation changed during send");
        }
    }
}

#[instrument(skip_all, fields(session_id = %session_id))]
async fn run(
    session_id: Uuid,
    ws_out_tx: mpsc::Sender<Message>,
    mut events_rx: mpsc::Receiver<SessionEvent>,
    events_tx: mpsc::Sender<SessionEvent>,
    deps: SessionActorDeps,
    tts_out_tx: mpsc::Sender<TtsOutput>,
    tts_generation: Arc<AtomicU64>,
) {
    let SessionActorDeps {
        settings,
        vad,
        asr,
        speaker_id,
        memory,
        agent,
        tts,
        agent_profile,
    } = deps;
    if let Err(e) = vad
        .add_session(
            session_id,
            settings.vad.sample_rate,
            settings.vad.audio_in_ring_ms,
            events_tx.clone(),
        )
        .await
    {
        error!(%session_id, error = %e, "failed to add vad session");
        send_init_error(&ws_out_tx, e.to_string()).await;
        return;
    }

    let session_token = CancellationToken::new();
    let mut state = SessionState {
        session_id,
        current_turn_id: Uuid::nil(),
        settings: settings.clone(),
        agent_profile,
        thinking_override: None,
        reasoning_effort_override: None,
        vad,
        asr,
        speaker_id,
        memory,
        agent,
        tts,
        ws_out_tx,
        events_tx: events_tx.clone(),
        tts_out_tx,
        tts_generation,
        session_token,
        turn_token: None,
        generation: 0,
        pending_segment_generation: 0,
        pending_asr: None,
        pending_asr_latency_ms: None,
        pending_speaker: None,
        pending_speaker_latency_ms: None,
        pending_audio: None,
        pending_segment_start: None,
        paused: false,
        current_speaker_id: None,
        speech: None,
    };

    while let Some(event) = events_rx.recv().await {
        trace!(?event, "session event");
        if state.handle_event(event).await == EventLoopControl::Break {
            break;
        }
    }

    info!(%session_id, "session closing");
    state.session_token.cancel();
    state.cancel_turn();
    state.vad.remove_session(session_id).await;
}

struct SessionState {
    session_id: Uuid,
    current_turn_id: Uuid,
    settings: Settings,
    agent_profile: Option<AgentProfile>,
    thinking_override: Option<bool>,
    reasoning_effort_override: Option<String>,
    vad: VadActorHandle,
    asr: AsrActorHandle,
    speaker_id: SpeakerIdActorHandle,
    memory: std::sync::Arc<MemoryClient>,
    agent: AgentActorHandle,
    tts: TtsActorHandle,
    ws_out_tx: mpsc::Sender<Message>,
    events_tx: mpsc::Sender<SessionEvent>,
    tts_out_tx: mpsc::Sender<TtsOutput>,
    tts_generation: Arc<AtomicU64>,
    session_token: CancellationToken,
    turn_token: Option<CancellationToken>,
    generation: u64,
    pending_segment_generation: u64,
    pending_asr: Option<Transcript>,
    pending_asr_latency_ms: Option<u128>,
    pending_speaker: Option<SpeakerMatch>,
    pending_speaker_latency_ms: Option<u128>,
    pending_audio: Option<Arc<[i16]>>,
    pending_segment_start: Option<std::time::Instant>,
    paused: bool,
    current_speaker_id: Option<Uuid>,
    speech: Option<SpeechPipe>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventLoopControl {
    Continue,
    Break,
}

impl SessionState {
    fn cancel_turn(&mut self) {
        if let Some(t) = self.turn_token.take() {
            t.cancel();
        }
    }

    async fn handle_event(&mut self, event: SessionEvent) -> EventLoopControl {
        match event {
            SessionEvent::Audio(samples) => {
                if !self.paused {
                    self.vad.send_audio(self.session_id, samples).await;
                }
            }
            SessionEvent::Pause => self.pause().await,
            SessionEvent::Resume => self.resume().await,
            SessionEvent::Close => return EventLoopControl::Break,
            SessionEvent::SetAgentConfig {
                thinking_enabled,
                reasoning_effort,
            } => {
                if let Some(v) = thinking_enabled {
                    self.thinking_override = Some(v);
                }
                if let Some(v) = reasoning_effort {
                    self.reasoning_effort_override = Some(v);
                }
            }
            SessionEvent::Segment { segment, audio } => {
                self.handle_segment(segment, audio).await;
            }
            SessionEvent::AsrResult {
                segment_generation,
                transcript,
                latency_ms,
                ..
            } => {
                self.handle_asr(segment_generation, transcript, latency_ms).await;
            }
            SessionEvent::SpeakerMatch {
                segment_generation,
                speaker,
                latency_ms,
                ..
            } => {
                self.handle_speaker_match(segment_generation, speaker, latency_ms).await;
            }
            SessionEvent::AgentDelta {
                generation,
                text,
                ..
            } => {
                self.handle_agent_delta(generation, text).await;
            }
            SessionEvent::AgentResponse {
                generation,
                response,
                latency_ms,
                total_ms,
                ..
            } => {
                self.handle_agent_response(generation, response, latency_ms, total_ms).await;
            }
            SessionEvent::Error {
                source,
                message,
                ..
            } => {
                error!(%source, %message, "session error");
                if source == "agent" {
                    // A failed agent stream never delivers a final response;
                    // close the speech pipe so TTS finishes and emits End.
                    let generation = self.generation;
                    self.finish_speech(generation).await;
                }
                if self.settings.forward_errors {
                    self
                        .send_text(json!({"type": "error", "source": source, "message": message}).to_string())
                        .await;
                }
            }
        }
        EventLoopControl::Continue
    }

    async fn pause(&mut self) {
        self.paused = true;
        self.cancel_turn();
        self.pending_asr = None;
        self.pending_asr_latency_ms = None;
        self.pending_speaker = None;
        self.pending_speaker_latency_ms = None;
        self.pending_audio = None;
        self.pending_segment_start = None;
        self.pending_segment_generation = self.pending_segment_generation.wrapping_add(1);
        self.send_text(json!({"type": "interrupt"}).to_string()).await;
        self.bump_generation();
        info!(%self.session_id, "paused");
    }

    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.tts_generation.store(self.generation, Ordering::SeqCst);
        // Any in-flight speech pipe belongs to the old generation; dropping it
        // closes the sentence channel so the TTS task ends.
        self.speech = None;
    }

    async fn resume(&mut self) {
        self.paused = false;
        self.vad.reset_session(self.session_id).await;
        info!(%self.session_id, "resumed");
    }

    async fn handle_segment(&mut self, _segment: VadSegment, audio: Arc<[i16]>) {
        self.pending_segment_generation = self.pending_segment_generation.wrapping_add(1);
        let segment_generation = self.pending_segment_generation;
        let turn_id = Uuid::new_v4();
        self.current_turn_id = turn_id;
        self.pending_asr = None;
        self.pending_asr_latency_ms = None;
        self.pending_speaker = None;
        self.pending_speaker_latency_ms = None;
        self.pending_audio = Some(audio.clone());
        self.pending_segment_start = Some(std::time::Instant::now());

        self.asr
            .transcribe(AsrJob {
                session_id: self.session_id,
                turn_id,
                segment_generation,
                audio: audio.clone(),
                sample_rate: self.settings.vad.sample_rate,
                reply: self.events_tx.clone(),
            })
            .await;

        self.speaker_id
            .identify(SpeakerIdJob {
                session_id: self.session_id,
                turn_id,
                segment_generation,
                audio,
                current_speaker: self.current_speaker_id,
                reply: self.events_tx.clone(),
            })
            .await;
    }

    async fn handle_asr(
        &mut self,
        segment_generation: u64,
        transcript: Transcript,
        latency_ms: u128,
    ) {
        if self.paused || segment_generation != self.pending_segment_generation {
            debug!(%self.session_id, %self.current_turn_id, segment_generation, pending = self.pending_segment_generation, "dropping stale asr result");
            return;
        }
        self.pending_asr = Some(transcript);
        self.pending_asr_latency_ms = Some(latency_ms);
        if self.pending_speaker.is_some() {
            self.process_user_turn().await;
        }
    }

    async fn handle_speaker_match(
        &mut self,
        segment_generation: u64,
        speaker: SpeakerMatch,
        latency_ms: u128,
    ) {
        if self.paused || segment_generation != self.pending_segment_generation {
            debug!(%self.session_id, %self.current_turn_id, segment_generation, pending = self.pending_segment_generation, "dropping stale speaker result");
            return;
        }
        if speaker.role == crate::speaker_id::SpeakerRole::Agent {
            debug!(%self.session_id, %self.current_turn_id, "dropping agent segment (echo)");
            self.vad.reset_session(self.session_id).await;
            self.pending_asr = None;
            self.pending_asr_latency_ms = None;
            self.pending_speaker = None;
            self.pending_speaker_latency_ms = None;
            self.pending_audio = None;
            return;
        }

        // The service's verdict is authoritative: it saw the acoustics, the
        // continuity hint we sent, and every known voice. The session only
        // has to follow through on a resolution — when a provisional
        // participant just turned out to be a known person, their memories
        // must move to the permanent id.
        if let Some(source) = speaker.resolved_from {
            info!(
                %self.session_id,
                %self.current_turn_id,
                provisional = %source,
                speaker_id = %speaker.id,
                label = ?speaker.label,
                "provisional participant resolved; merging memories"
            );
            let memory = self.memory.clone();
            let (session_id, turn_id) = (self.session_id, self.current_turn_id);
            let target = speaker.id;
            tokio::spawn(async move {
                if let Err(e) = memory
                    .merge_speakers(source, target, session_id, turn_id)
                    .await
                {
                    warn!(
                        %session_id, %source, %target, error = %e,
                        "memory merge after resolution failed; retried on next resolution"
                    );
                }
            });
        }

        self.current_speaker_id = Some(speaker.id);
        self.pending_speaker = Some(speaker);
        self.pending_speaker_latency_ms = Some(latency_ms);
        if self.pending_asr.is_some() {
            self.process_user_turn().await;
        }
    }

    async fn process_user_turn(&mut self) {
        let (Some(transcript), Some(speaker)) =
            (self.pending_asr.take(), self.pending_speaker.take())
        else {
            return;
        };
        let asr_ms = self.pending_asr_latency_ms.take();
        let speaker_id_ms = self.pending_speaker_latency_ms.take();
        let speaker_match_ms = speaker_id_ms;
        let audio = self.pending_audio.take();
        let segment_latency_ms = self
            .pending_segment_start
            .take()
            .map_or(0u128, |t| t.elapsed().as_millis());

        if transcript.text.trim().is_empty() {
            debug!(%self.session_id, %self.current_turn_id, "skipping empty transcript");
            return;
        }

        // `duration_ms` measures the whole segment, trailing VAD silence
        // included, so it is never below VAD_MIN_SILENCE_DURATION_MS. With
        // that at 800 and the floor at 500 the duration half of this gate
        // cannot fire, and word_count does all the filtering — measured, not
        // assumed. It is kept rather than deleted because it is dormant, not
        // dead: lower VAD_MIN_SILENCE_DURATION_MS under 500 and it wakes up
        // (segments of 608ms were observed at VAD=200).
        let duration_ms = audio
            .as_ref()
            .map_or(0, |a| audio_duration_ms(a, self.settings.vad.sample_rate));
        let word_count = transcript.text.split_whitespace().count();
        if duration_ms < self.settings.session.min_turn_duration_ms
            || word_count < self.settings.session.min_turn_words
        {
            info!(
                %self.session_id,
                %self.current_turn_id,
                duration_ms,
                word_count,
                text = %transcript.text,
                "ignoring short/filler user turn"
            );
            self.vad.reset_session(self.session_id).await;
            return;
        }

        let user_event = UserTranscriptEvent {
            typ: "user_transcript",
            inner: TranscriptEvent {
                speaker_label: speaker.label.clone(),
                text: transcript.text.clone(),
                latency_ms: Some(segment_latency_ms),
                asr_ms,
                speaker_id_ms,
                speaker_match_ms,
            },
        };
        self.send_text(serde_json::to_string(&user_event).unwrap_or_default())
            .await;

        self.cancel_turn();
        let turn_token = self.session_token.child_token();
        self.turn_token = Some(turn_token.clone());

        let seg_start_epoch_ms = chrono::Utc::now().timestamp_millis();
        let seg_start = std::time::Instant::now();
        let turn_id = self.current_turn_id;
        let result = SegmentResult {
            session_id: self.session_id,
            turn_id,
            transcript,
            speaker_id: speaker.id,
            speaker_label: speaker.label,
            trusted: speaker.trusted,
            seg_start_epoch_ms,
            seg_start,
            agent_profile_id: self.agent_profile.as_ref().map(|p| p.id.clone()),
            thinking_enabled_override: self.thinking_override,
            reasoning_effort_override: self.reasoning_effort_override.clone(),
        };

        self.send_text(json!({"type": "interrupt"}).to_string()).await;
        self.bump_generation();
        self.vad.reset_session(self.session_id).await;

        let generation = self.generation;
        self.agent
            .send(AgentJob {
                session_id: self.session_id,
                turn_id,
                generation,
                result,
                reply: self.events_tx.clone(),
                cancel: turn_token,
            })
            .await;
    }

    async fn handle_agent_delta(&mut self, generation: u64, text: String) {
        if self.paused || generation != self.generation {
            debug!(%self.session_id, %self.current_turn_id, generation, current = self.generation, "agent delta dropped for stale turn");
            return;
        }
        self.send_text(json!({"type": "agent_delta", "text": text, "gen": generation}).to_string())
            .await;

        if self.speech.as_ref().is_none_or(|p| p.generation != generation) {
            let Some(turn_token) = self.turn_token.clone() else {
                return;
            };
            // Exactly one Start per generation: the client resets its audio
            // context on every tts_start and would drop queued audio.
            let _ = self
                .tts_out_tx
                .send(TtsOutput::Start {
                    generation,
                    sample_rate: 24_000,
                })
                .await;
            let (tx, text_rx) = mpsc::channel(SPEECH_PIPE_CAPACITY);
            self.tts
                .synthesize_stream(TtsStreamJob {
                    session_id: self.session_id,
                    turn_id: self.current_turn_id,
                    generation,
                    text_rx,
                    voice: self.agent_profile.as_ref().and_then(|p| p.voice.clone()),
                    tts_out_tx: self.tts_out_tx.clone(),
                    reply: self.events_tx.clone(),
                    cancel: turn_token,
                })
                .await;
            self.speech = Some(SpeechPipe {
                generation,
                tx,
                chunker: SentenceChunker::new(
                    self.settings.tts.sentence_min_chars,
                    self.settings.tts.sentence_max_chars,
                ),
            });
        }

        let mut pipe_closed = false;
        if let Some(pipe) = self.speech.as_mut() {
            for sentence in pipe.chunker.push(&text) {
                if pipe.tx.send(sentence).await.is_err() {
                    pipe_closed = true;
                    break;
                }
            }
        }
        if pipe_closed {
            self.speech = None;
        }
    }

    /// Close the streamed-speech pipe for the current turn, sending any
    /// unterminated remainder first. No-op when nothing was streamed.
    async fn finish_speech(&mut self, generation: u64) -> bool {
        if self.speech.as_ref().is_none_or(|p| p.generation != generation) {
            return false;
        }
        if let Some(mut pipe) = self.speech.take() {
            if let Some(rest) = pipe.chunker.flush() {
                let _ = pipe.tx.send(rest).await;
            }
        }
        true
    }

    async fn handle_agent_response(
        &mut self,
        generation: u64,
        response: AgentResponse,
        latency_ms: u128,
        total_ms: u128,
    ) {
        if self.paused || generation != self.generation {
            debug!(%self.session_id, %self.current_turn_id, generation, current = self.generation, "agent response dropped for stale turn");
            return;
        }

        let event = AgentResponseEvent {
            typ: "agent_response",
            text: response.text.clone(),
            thinking: response.thinking,
            tool_calls: response.tool_calls,
            latency_ms: Some(latency_ms),
            total_ms: Some(total_ms),
        };
        self.send_text(serde_json::to_string(&event).unwrap_or_default())
            .await;

        self.vad.reset_session(self.session_id).await;

        if self.finish_speech(generation).await {
            // Turn was spoken incrementally from deltas; the pipe close ends it.
            return;
        }

        if !response.text.is_empty() {
            if let Some(turn_token) = self.turn_token.clone() {
                let generation = self.generation;
                let _ = self
                    .tts_out_tx
                    .send(TtsOutput::Start {
                        generation,
                        sample_rate: 24_000,
                    })
                    .await;
                self.tts
                    .synthesize(TtsJob {
                        session_id: self.session_id,
                        turn_id: self.current_turn_id,
                        generation,
                        text: response.text,
                        voice: self.agent_profile.as_ref().and_then(|p| p.voice.clone()),
                        tts_out_tx: self.tts_out_tx.clone(),
                        reply: self.events_tx.clone(),
                        cancel: turn_token,
                    })
                    .await;
            }
        }
    }

    async fn send_text(&self, text: impl Into<String>) {
        let _ = self
            .ws_out_tx
            .send(Message::Text(Utf8Bytes::from(text.into())))
            .await;
    }
}

fn audio_duration_ms(audio: &[i16], sample_rate: u32) -> u64 {
    u64::try_from(audio.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(1000)
        / u64::from(sample_rate)
}
