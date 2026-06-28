# Pipeline Redesign — Queue & Event Architecture

## Problem

Three bugs from one root cause: `handleTtsEnd()` drops AudioContext reference.

```
handleTtsEnd() → ttsStream = null → AudioContext handle lost
stopCurrentAudio() → checks ttsStream.ctx → null → does nothing
Old audio plays forever. New audio overlaps.
```

Also: `websocket.rs` is missing `"stream": true` in TTS request, so TTS buffers full response before sending.

## New model

Pipeline = five independent tasks connected by queues. One event bus for control.

```
                    ┌─────────────┐
  browser ◄────────►│ WS HANDLER  │◄──────────┐
  (WebSocket)       │ (hub)       │           │
                    └──┬───┬───┬──┘           │
                       │   │   │              │
            ┌──────────┘   │   └──────────┐   │
            ▼              ▼              ▼   │
       audio_tx       event_rx        tts_rx  │
       (mpsc)         (broadcast)     (mpsc)  │
            │              ▲              │   │
            ▼              │              │   │
      ┌──────────┐   ┌─────┴──────┐      │   │
      │ VAD TASK │   │  SEGMENT   │      │   │
      │          │──▶│ PROCESSOR  │      │   │
      │buffer+   │   │            │      │   │
      │ Silero   │   │Whisper+Spk │      │   │
      └──────────┘   └──┬────┬────┘      │   │
            │           │    │           │   │
        segment_tx      │    └───────────┼───┘
        (mpsc)          │       agent_tx │
                        │       (mpsc)   │
                        │           │    │
                        │      ┌────┴────┴──┐
                        │      │ AGENT TASK │
                        │      │ (upstream) │
                        │      └────────────┘
                        │
                        ▼
                   event_tx ──► Interrupt, Transcript, AgentResponse, TtsEnded
                   (broadcast, 1 writer per task)
```

## Queues

| Channel | Type | Sender | Receiver | Content |
|---|---|---|---|---|
| `audio_tx` | mpsc | WS handler | VAD task | `AudioEvent` (Chunk or Close) |
| `segment_tx` | mpsc | VAD task | Segment processor | `SegmentWithAudio { segment, audio: Vec<i16> }` |
| `event_tx` | broadcast | Segment processor, Agent task, TTS task | WS handler | `PipelineEvent` |
| `agent_tx` | mpsc | Segment processor | Agent task | `SegmentResult` |
| `tts_tx` | mpsc | TTS task (spawned) | WS handler | `Vec<u8>` (raw 24kHz PCM) |

## Events

```rust
enum PipelineEvent {
    Interrupt,                                        // stop TTS, tell browser
    Transcript { speaker_label: Option<String>, text: String },
    AgentResponse { text: String, thinking: Option<String> },
    TtsEnded,                                         // TTS stream finished
}
```

## Tasks

### 1. VAD task

```
Input:  audio_rx (AudioEvent)
Output: segment_tx (SegmentWithAudio)
Owns:   SampleBuffer, SileroVad

Loop:
  audio_rx.recv() →
    Chunk(samples):
      buffer.extend(samples)
      vad.process(samples) → segments
      for each segment: extract audio from buffer → segment_tx.send(segment, audio)
      truncate buffer before last segment end
    Close:
      vad.flush() → final segment → segment_tx.send()
      exit
```

VAD does NOT check speech onset. Does NOT send interrupts. Just produces segments.

### 2. Segment processor

```
Input:  segment_rx (SegmentWithAudio)
Output: event_tx (Interrupt, Transcript), agent_tx (SegmentResult)
Deps:   WhisperClient, SpeakerIdClient, SpeakerMatcher

Loop:
  segment_rx.recv() →
    pad audio (+200ms silence each side)
    parallel: whisper.transcribe(), speaker_id.embed()
    speaker_matcher.identify(embedding) → speaker

    if speaker.role == Agent → continue (echo, skip)

    // CONFIRMED USER SPEECH
    event_tx.send(Interrupt)
    event_tx.send(Transcript { label, text })
    agent_tx.send(SegmentResult { ... })
```

Single interrupt point. Only fires when speaker-id confirms human voice. Cannot fire on echo.

### 3. Agent task

```
Input:  agent_rx (SegmentResult)
Output: event_tx (AgentResponse)
Dep:    UpstreamSender

Loop:
  agent_rx.recv() →
    upstream.send(result) →
      Some(response) → event_tx.send(AgentResponse { text, thinking })
      None → skip
```

Thin wrapper. Decouples segment processing from agent latency.

### 4. TTS task (spawned per response)

```
Input:  text, tts_cfg, tts_tx (Vec<u8>), event_tx
Output: tts_tx (audio chunks), event_tx (TtsEnded)

  POST /v1/audio/speech → streaming response (24kHz PCM)
  for each chunk: tts_tx.send(chunk_bytes)
  event_tx.send(TtsEnded)
```

Uses `"stream": true` in request body. No `tts_start`/`tts_end` text messages — caller (WS handler) sends those.

### 5. WebSocket handler (hub)

```
Owns: all tx channel ends
Spawns: VAD task, Segment processor, Agent task

State:
  tts_handle: Option<JoinHandle<()>>  // current TTS task
  ws_sender, ws_receiver               // split WebSocket

Loop:
  // 1. Drain ALL events first (priority — interrupt always processed before audio)
  while event_rx.try_recv() →
    Interrupt:
      tts_handle.abort()
      drain tts_rx
      ws_send("interrupt")
    Transcript { label, text }:
      ws_send(json({ speaker_label, text }))
    AgentResponse { text, thinking }:
      ws_send(json({ text, thinking }))
      tts_handle.abort()              // kill old TTS
      drain tts_rx
      ws_send("interrupt")            // tell browser to stop old audio
      ws_send("tts_start", 24000)     // tell browser to open new context
      spawn TTS task → writes to tts_tx, sends TtsEnded on completion
    TtsEnded:
      ws_send("tts_end")

  // 2. select! on data channels
  tokio::select! {
    msg = ws_receiver.next():
      Binary(bytes) → audio_tx.send(Chunk(bytes_to_i16(bytes)))
      Close/None → audio_tx.send(Close); break
    chunk = tts_rx.recv():
      ws_send(Binary(chunk))
  }
```

Events drained before every select! iteration. TTS chunks can never starve interrupts.

## Interrupt flow (end to end)

```
1. User speaks → mic → PCM → WS handler → audio_tx → VAD task
2. VAD produces segment → segment_tx → Segment processor
3. Parallel: Whisper transcribes, SpeakerID embeds
4. SpeakerMatcher returns speaker role = User (not Agent/echo)
5. segment processor → event_tx.send(Interrupt)
6. WS handler drains events:
   - Interrupt → tts_handle.abort(), drain tts_rx, ws_send("interrupt")
7. Browser receives "interrupt":
   - ttsCtx.close() → all scheduled audio stops
   - ttsCtx = null
8. Segment processor continues:
   - event_tx.send(Transcript) → WS handler → browser UI
   - agent_tx.send(SegmentResult) → Agent task
9. Agent task → upstream HTTP → AgentResponse → event_tx.send(AgentResponse)
10. WS handler drains events:
    - AgentResponse → ws_send(response JSON), ws_send("interrupt"),
      ws_send("tts_start"), spawn TTS task
11. TTS streams → tts_rx → WS handler → browser → scheduled on new AudioContext
12. TTS finishes → event_tx.send(TtsEnded) → ws_send("tts_end")
```

Interrupt fires at step 5 (first moment backend knows it's user speech). Browser stops audio at step 7. Old audio is dead before agent even begins responding (step 8+).

## Browser changes

```javascript
let ttsCtx = null;         // AudioContext, survives tts_end
let ttsNextTime = 0;

function stopAudio() {
    if (ttsCtx) {
        ttsCtx.close();    // stops ALL scheduled sources
        ttsCtx = null;
    }
}

function handleTtsStart(sampleRate) {
    stopAudio();
    ttsCtx = new AudioContext({ sampleRate });
    ttsNextTime = ttsCtx.currentTime + 0.05;
}

function handleTtsChunk(buffer) {
    if (!ttsCtx) return;
    // decode Int16 → Float32 → AudioBuffer → schedule at ttsNextTime
    // ttsNextTime += duration
}

function handleTtsEnd() {
    // ttsCtx stays alive — needed for stopAudio() on interrupt
}
```

Key fix: `ttsCtx` is a standalone variable, never nulled by `tts_end`. `stopAudio()` always has the handle.

## What's removed

| Removed | Reason |
|---|---|
| `Session::run()` monolithic loop | Split into 3 tasks |
| VAD-onset Interrupt (line 154) | VAD can't tell user from echo |
| `drain_pending()` + Interrupt (line 167) | Same VAD blindness, hack to detect concurrent speech |
| Response-handler Interrupt (line 202) | Redundant — Interrupt already fired at speaker-id |
| `SessionEvent` enum | Replaced by `PipelineEvent` |
| `SessionHandle` struct | Tasks spawned directly |
| `TtsChunk` enum (Text/Binary) | Binary only; start/end sent as separate WS messages |
| `abort_tts` closure | Inline in event handler |

## What stays unchanged

- `vad/silero.rs` — SileroVad ONNX inference
- `vad/mod.rs` — Vad trait
- `whisper/` — WhisperClient + OpenAI implementation
- `speaker_id/` — SpeakerIdClient
- `speaker/` — SpeakerMatcher
- `upstream/` — UpstreamSender
- `tts/mod.rs` — TtsClient (used by enrollment)
- `tts/resample.rs` — resampler
- `session/sample_buffer.rs` — ring buffer
- `ai_memory/`, `enrollment/`, `config.rs`, `state.rs`
- `agent/main.py` — LLM agent
- All Docker / compose config

## Files changed

| File | Changes |
|---|---|
| `session/mod.rs` | Replace `Session` struct + `run()` with `vad_task()` and `segment_processor()` free functions. Remove `SessionHandle`, `SessionEvent`. Keep `AudioEvent`, `TranscriptEvent`. Add `PipelineEvent`, `SegmentWithAudio`. |
| `handler/websocket.rs` | Replace monolithic select! + session event handling with channel setup + task spawn + event drain + data select!. Add `"stream": true` to TTS request. Simplify `stream_tts` to binary-only. |
| `web-ui/index.html` | Split `ttsCtx` from `ttsStream`. `handleTtsEnd` doesn't null `ttsCtx`. `stopAudio()` closes `ttsCtx` directly. |

## Order of implementation

1. **`session/mod.rs`** — write `vad_task()` and `segment_processor()` functions. Write `PipelineEvent` and `SegmentWithAudio` types. Remove old `Session` code.
2. **`handler/websocket.rs`** — rewrite handler with event drain + data select!. Spawn tasks from step 1.
3. **`web-ui/index.html`** — fix `ttsCtx` reference bug.
4. **Test** — `cargo check`, `cargo test`, docker compose build + up, manual E2E.
