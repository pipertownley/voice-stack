# Audio Pipeline — Full Architecture & Interrupt Flow Analysis

> Generated 2026-06-27

## System Overview

```mermaid
graph TB
    subgraph Browser["Browser (web-ui)"]
        MIC[Mic capture<br/>16kHz PCM]
        WS_CLIENT[WebSocket Client]
        TTS_PLAY[TTS playback<br/>24kHz AudioContext<br/>scheduled playback]
        VU[VU Meter]
    end

    subgraph Pipeline["audio-pipeline (Rust/Axum)"]
        WS_HANDLER[WebSocket Handler<br/>handler/websocket.rs]
        SESSION[Session State Machine<br/>session/mod.rs]
        VAD[Silero VAD<br/>vad/silero.rs]
        SAMPLES[SampleBuffer<br/>Ring buffer]
    end

    subgraph ASR["Speech Recognition"]
        WHISPER[Whisper ASR<br/>HTTP POST /v1/audio/transcriptions]
    end

    subgraph Speaker["Speaker Identification"]
        SPK_ID[Speaker ID<br/>HTTP POST /embed]
        SPK_MATCH[Speaker Matcher<br/>ai-memory queries]
    end

    subgraph Agent["Agent (Python/FastAPI)"]
        LLM[LLM with tools<br/>DeepSeek v4-flash<br/>tools: remember_fact, recall_fact, set_speaker_name]
        CONV[Conversation history<br/>per-session dict]
    end

    subgraph TTS["Text-to-Speech"]
        TTS_SVC[Voxtral-4B-TTS<br/>HTTP POST /v1/audio/speech<br/>streaming 24kHz PCM]
    end

    subgraph Memory["ai-memory (Rust/pgvector)"]
        VOICE_DB[(Voice Profiles<br/>pgvector store)]
        FACTS_DB[(Agent Facts<br/>pgvector store)]
    end

    MIC -->|16kHz PCM ArrayBuffer| WS_CLIENT
    WS_CLIENT <-->|WebSocket<br/>Binary: PCM<br/>Text: JSON events| WS_HANDLER
    WS_HANDLER -->|AudioEvent::Chunk| SESSION
    SESSION -->|VadSegment| VAD
    SESSION -->|SessionEvent| WS_HANDLER
    SESSION -->|segment audio| SAMPLES

    SESSION -->|parallel| WHISPER
    SESSION -->|parallel| SPK_ID
    SPK_ID -->|Vec<f32> embedding| SPK_MATCH
    SPK_MATCH -->|SpeakerMatch| SESSION
    WHISPER -->|Transcript| SESSION
    SESSION -->|SegmentResult| AGENT

    AGENT -->|AgentResponse| SESSION
    WS_HANDLER -->|TTS request| TTS_SVC
    TTS_SVC -->|streaming 24kHz PCM| WS_HANDLER
    WS_HANDLER -->|tts_start, binary chunks, tts_end| WS_CLIENT
    WS_CLIENT -->|scheduled playback| TTS_PLAY

    SPK_MATCH -->|HTTP| VOICE_DB
    AGENT -->|HTTP| FACTS_DB
```

## Core Data Flow (per audio chunk)

```mermaid
sequenceDiagram
    participant Client as Browser
    participant WS as WebSocket Handler
    participant Session as Session::run()
    participant VAD as SileroVad
    participant Whisper as Whisper ASR
    participant SpkID as Speaker ID
    participant Agent as Agent LLM
    participant TTS as TTS Service

    Client->>WS: Binary PCM (16kHz, 4096 samples)
    WS->>Session: AudioEvent::Chunk(Vec<i16>)

    Note over Session,VAD: spawn_blocking
    Session->>VAD: process(samples, 16000)
    VAD-->>Session: (segments, was_speaking, now_speaking)

    alt Speech onset (!was && now)
        Session->>WS: SessionEvent::Interrupt
        WS->>WS: abort_tts()
        WS->>Client: {"type":"interrupt"}
    end

    loop For each completed segment
        Session->>Session: get_range(start, end) from SampleBuffer
        par Parallel
            Session->>Whisper: transcribe(padded_audio)
            Session->>SpkID: embed(raw_samples)
        end
        Whisper-->>Session: Transcript { text, words }
        SpkID-->>Session: Vec<f32> embedding

        Session->>Session: speaker_matcher.identify(embedding)

        alt Speaker is Agent (TTS echo)
            Session->>Session: drop segment, return None
        else Speaker is User
            Session->>Client: SessionEvent::Transcript(TranscriptEvent)

            Session->>Agent: SegmentResult (via upstream HTTP)
            Agent->>Agent: build prompt, run LLM with tools
            Agent-->>Session: AgentResponse { text, thinking }

            Session->>Session: drain_pending() - detect new speech
            alt New speech during upstream call
                Session->>WS: SessionEvent::Interrupt
                WS->>WS: abort_tts()
                WS->>Client: {"type":"interrupt"}
            else No new speech
                Session->>WS: SessionEvent::Response(ResponseEvent)
                WS->>WS: abort_tts() + send interrupt
                WS->>Client: response JSON
                WS->>TTS: stream_tts(text)
                TTS-->>WS: 24kHz PCM stream
                WS->>Client: {"type":"tts_start"}
                WS->>Client: [binary chunks...]
                WS->>Client: {"type":"tts_end"}
            end
        end
    end
```

## WebSocket Message Types

### Client → Server (Binary only)
| Direction | Format | Content |
|-----------|--------|---------|
| Send | Binary (ArrayBuffer) | 16kHz mono 16-bit LE PCM, 4096 sample chunks |

### Server → Client (JSON Text)
| `type` field | Additional fields | Client handler | Purpose |
|---|---|---|---|
| `"interrupt"` | — | `stopCurrentAudio()` | Stop TTS playback immediately |
| `"tts_start"` | `sample_rate: 24000` | `handleTtsStart(sr)` | New TTS stream begins |
| `"tts_end"` | — | `handleTtsEnd()` | TTS stream finished |
| (transcript) | `speaker_label`, `text` | `addTurn(label, text, false)` | User speech transcription |
| (response) | `text`, `thinking?` | `addTurn('Agent', text, true, thinking)` | Agent response |

### Server → Client (Binary)
| Format | Content |
|--------|---------|
| Binary (ArrayBuffer) | 24kHz mono 16-bit LE PCM, variable size from TTS streaming |

## Session State Machine

```
                   ┌─────────────────────────────────────┐
                   │         IDLE (waiting for chunk)     │
                   └────┬────────────────────────────┬───┘
                        │                            │
                   Chunk received               Close received
                        │                            │
                        ▼                            ▼
              ┌─────────────────┐         ┌─────────────────┐
              │  VAD.process()  │         │   VAD.flush()   │
              │  per-chunk      │         │  final segment  │
              └────┬────────────┘         └────┬────────────┘
                   │                            │
         ┌─────────┼─────────┐        ┌────────┼────────┐
         │         │         │        │        │        │
    no speech  speech   segments    segment   none    break
    detected   onset    completed   found      │
         │         │         │        │        │
         ▼         ▼         ▼        ▼        │
       IDLE    Interrupt   FOR_EACH  process   │
               (always)    SEGMENT   send Resp │
                           │                   │
                           ▼                   ▼
                    ┌──────────────┐     SESSION END
                    │process_seg() │
                    └──────┬───────┘
                           │
                    ┌──────┼──────┐
                    │             │
               agent resp     None/error
                    │             │
                    ▼             ▼
              drain_pending    next seg
                    │
            ┌───────┼───────┐
            │               │
        new speech      no speech
        detected        │
            │           ▼
            ▼      send Response
        Interrupt   (agent resp)
        break
```

## Interrupt Path — Three Trigger Points

**Current code** (after fix, lines from session/mod.rs):

### Trigger 1: Speech Onset (line 154)
```rust
if !was_speaking && now_speaking {
    let _ = self.ev_tx.send(SessionEvent::Interrupt);
}
```
Fires on first VAD frame detecting speech after silence. Unconditional — no timing gate. WebSocket handler receives `Interrupt`, calls `abort_tts()` (kills TTS task, drains tts_rx channel), sends `{"type":"interrupt"}` to client.

### Trigger 2: Drain Pending (line 167)
```rust
let interrupted = self.drain_pending(&mut rx, &mut buffer).await;
if interrupted || (num_segments > 1 && !is_last) {
    let _ = self.ev_tx.send(SessionEvent::Interrupt);
    vad.blocking_lock().reset_speech();
    break;
}
```
Fires when user started speaking again while the upstream call (agent LLM) was processing previous utterance. Abandons current batch, resets VAD tracking.

### Trigger 3: Response Handler (websocket.rs line 203)
```rust
if !ev.text.is_empty() {
    abort_tts(&mut tts_task, &mut tts_rx);
    let _ = ws_sender.send(Message::Text(r#"{"type":"interrupt"}"#.into())).await;
    // spawn new TTS...
}
```
Safety net: when a new agent response arrives, always sends interrupt to client to stop any previous TTS playback before starting new TTS stream.

## Key Data Types

### AudioEvent (session/mod.rs:66)
```rust
pub enum AudioEvent {
    Chunk(Vec<i16>),  // PCM samples from browser mic
    Close,            // Graceful session end
}
```

### SessionEvent (session/mod.rs:32)
```rust
pub enum SessionEvent {
    Transcript(TranscriptEvent),  // User speech transcribed
    Response(ResponseEvent),      // Agent reply
    Interrupt,                    // Stop TTS, user is speaking
    Done,                         // Session finished
}
```

### TranscriptEvent (session/mod.rs:19)
```rust
pub struct TranscriptEvent {
    pub speaker_label: Option<String>,  // Matched speaker name
    pub text: String,                   // Whisper transcription
}
```

### ResponseEvent (session/mod.rs:25)
```rust
pub struct ResponseEvent {
    pub text: String,                    // Agent response text
    pub thinking: Option<String>,        // LLM chain-of-thought
}
```

### VadSegment (vad/mod.rs:8)
```rust
pub struct VadSegment {
    pub start_sample: usize,  // Sample offset since session start
    pub end_sample: usize,
}
```

### SegmentResult (upstream/mod.rs:9)
```rust
pub struct SegmentResult {
    pub session_id: Uuid,
    pub segment: SegmentInterval,       // { start_ms, end_ms }
    pub transcript: Transcript,         // { text, words, language }
    pub speaker_id: Uuid,
    pub speaker_label: Option<String>,
}
```

### AgentResponse (upstream/mod.rs:42)
```rust
pub struct AgentResponse {
    pub text: String,
    pub thinking: Option<String>,
}
```

### TtsChunk (handler/websocket.rs:19)
```rust
enum TtsChunk {
    Text(String),    // JSON: tts_start or tts_end
    Binary(Vec<u8>), // 24kHz PCM bytes
}
```

## Client-Side TTS Playback

```
TTS chunks arrive via WebSocket

tts_start ──> stopCurrentAudio()
              new AudioContext({sampleRate:24000})
              ttsStream = { ctx, nextTime: ctx.currentTime + 0.05 }

[binary]  ──> if !ttsStream → return
              decode Int16 → Float32Array
              audioBuf = ctx.createBuffer(1, len, rate)
              source = ctx.createBufferSource()
              source.buffer = audioBuf
              source.connect(ctx.destination)
              source.start(ttsStream.nextTime)
              nextTime += audioBuf.duration

tts_end   ──> ttsStream = null  (scheduled buffers continue playing)

interrupt ──> ttsStream.ctx.close()  (async, stops all audio)
              ttsStream = null
```

## Client State Variables

| Variable | Type | Role |
|---|---|---|
| `ws` | WebSocket | Connection to audio-pipeline |
| `ttsStream` | `{ ctx: AudioContext, nextTime: number } \| null` | TTS playback queue |
| `audioContext` | AudioContext (16kHz) | Mic input pipeline |
| `mediaRecorder` | `{ stream, scriptNode, source }` | Mic capture artifacts |
| `analyser` | AnalyserNode | VU meter |
| `sessionActive` | boolean | Guard flag |
| `micPaused` | boolean | Pause mic transmission |
| `currentAudioCtx/Src` | (legacy) | Unused fallback playback paths |

## VAD State Machine (Silero)

SileroVad uses ONNX LSTM model. Processes 512-sample frames at 16kHz (32ms each).

```
ONNX inputs: [audio_frame, hidden_state, sample_rate]
ONNX outputs: [speech_probability, new_hidden_state]

Per frame decision (process_frame):
  prob > threshold? (default 0.5)
    │
  is_speech?
    │
  State machine:
  
  (No speech tracking, Speech detected)
    → current_speech_start = chunk_start
    → continue tracking

  (Tracking, Speech continues)
    → reset silence counter
    → extend ongoing segment

  (Tracking, Silence)
    → accumulate silence_samples
    → if silence >= min_silence_samples (500ms default)
        AND segment_len >= min_speech_samples (250ms default)
      → emit VadSegment { start, end }
    → else if too short
      → discard

  (No tracking, Silence)
    → nothing

Speech is lost when:
- reset_speech() called during tracking (clears current_speech_start)
- segment too short (<250ms)
- never reaches silence threshold (no segment emitted)
```

## Config Defaults (docker-compose overrides)

| Setting | Default | docker-compose |
|---|---|---|
| VAD threshold | 0.5 | 0.5 |
| VAD min_speech_duration_ms | 250 | 250 |
| VAD min_silence_duration_ms | 500 | 500 |
| VAD sample_rate | 16000 | 16000 |
| Whisper timeout_ms | 30000 | 30000 |
| Speaker ID timeout_ms | 10000 | 10000 |
| Speaker match_threshold | 0.5 | **0.65** |
| Upstream timeout_ms | 10000 | 10000 |
| TTS timeout_ms | 60000 | 60000 |
| TTS voice | casual_female | **es_female** |
| TTS language | English | English |
| Ring buffer seconds | 30 | 30 |
| Agent session timeout | 60s | 60s |

## Interrupt Bug Analysis — Critical Path

### The Bug
User interrupts agent while TTS is speaking. User's speech reaches agent, agent responds. Old TTS audio continues playing, overlaps with new TTS response.

### Root Cause Candidates

**Candidate A — VAD Echo Corruption**
If TTS audio from speakers bleeds into microphone, VAD continuously detects "speech." `speech_ongoing()` stays `true`. The onset interrupt condition `!was_speaking && now_speaking` NEVER fires because `was_speaking` is always `true` during TTS playback. The user's actual speech is subsumed into the ongoing VAD tracking, no silence→speech transition is detected.

Evidence: Browser requests `echoCancellation: true`, but this may be insufficient with loud speakers. Speaker-id correctly identifies user voice (not agent), so segments DO complete and get processed — but onset interrupt already missed its window.

**Candidate B — select! Starvation**
In WebSocket handler's `tokio::select!`, if `tts_rx.recv()` is consistently ready (long TTS paragraph = hundreds of chunks), `event_rx.recv()` may be delayed. The `Interrupt` event from Session sits in the channel while TTS chunks are forwarded. By the time the interrupt reaches the client, many seconds of old TTS audio have already been played.

**Candidate C — Race in abort_tts**
`h.abort()` is async cooperative cancellation. The TTS task's `stream_tts` function may send chunks to `tts_rx` AFTER the `while tts_rx.try_recv().is_ok() {}` drain completes. These late chunks get forwarded to client via next select! iteration. If they arrive after new `tts_start`, they're scheduled on the NEW AudioContext, playing old audio alongside new.

**Candidate D — stopCurrentAudio Ineffective**
`AudioContext.close()` is async (returns Promise, not awaited). Old audio sources may continue playing for a brief moment after close. Combined with Candidate C, late chunks may start playing on new AudioContext before old context fully closes.

### Most Likely: Candidate A + B

VAD echo keeps `was_speaking = true` → onset interrupt never fires (A). WebSocket handler's select! delays event processing while TTS chunks flow (B). By the time the segment completes, speaker-id identifies the user, agent responds, and the Response handler sends its interrupt, the old TTS has been dumping chunks for seconds. The client's `stopCurrentAudio()` stops some but not all old audio.

### Verification Steps

1. **Check VAD echo**: Add logging to VAD `speech_ongoing()` during TTS. If always `true` during playback, echo is corrupting VAD.
2. **Check interrupt latency**: Log timestamp when `SessionEvent::Interrupt` is sent vs. when WebSocket handler receives it.
3. **Check client message order**: Log every WS message received in browser console. Verify interrupt arrives before new `tts_start`.
4. **Test with headphones**: Eliminate echo. If interrupt works with headphones, Candidate A confirmed.

### Fix Directions

**If Candidate A (echo)**: Inject interrupt at speaker-id verification point. When speaker is identified as User (not Agent) and TTS is playing, immediately abort TTS + send interrupt. This bypasses VAD state entirely.

**If Candidate B (starvation)**: Add priority queue or dedicated channel for Interrupt events. Or use `tokio::select!` biasing.

**If Candidate C (race)**: After `h.abort()`, add a short delay before draining `tts_rx` to allow cancellation to take effect. Or use `AbortHandle::is_finished()` to check.

**If Candidate D (close async)**: Await `ctx.close()` promise in `stopCurrentAudio()`. Or use `ctx.suspend()` first, then `close()`.
