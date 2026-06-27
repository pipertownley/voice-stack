# Audio Pipeline Architecture

## Status

Draft — under review.

## Workspace layout

`audio-pipeline` is one crate in the `voice-stack` Cargo workspace:

```
voice-stack/
├── Cargo.toml                 # workspace definition
├── docker-compose.yml         # local dev / integration stack
├── ai-memory/
│   └── Dockerfile
├── speaker-id/                # Rust implementation (x86_64 Linux)
│   └── Dockerfile
├── speaker-id-py/             # Python implementation (ARM64 Mac dev)
│   ├── Dockerfile
│   ├── main.py
│   ├── model/
│   │   ├── model.py
│   │   └── speakerCNN.plt
│   └── requirements.txt
└── audio-pipeline/            # this crate
    └── Dockerfile
```

All three services share a single `target/` directory and are orchestrated with Docker Compose for local development and integration tests.

## Overview

This service receives a real-time audio stream, detects speech using a Voice Activity Detector (VAD), forwards each detected speech segment to two models in parallel, aligns their results by timestamp, and sends a combined payload to an upstream service.

The two models are:

1. **Whisper** — automatic speech recognition (ASR) with word-level timestamps.
2. **speaker-id** — an existing service that extracts a 128-dimensional speaker embedding from raw 16-bit PCM audio.

The service must support multiple concurrent sessions, each with its own isolated audio stream, state, and output sequence.

## Goals

- Accept one or more real-time audio streams.
- Run VAD continuously on each stream.
- Dispatch detected speech segments to Whisper and `speaker-id` concurrently.
- Combine ASR transcripts, word timestamps, and speaker embeddings into a single per-segment payload.
- Forward combined payloads to an upstream service in the correct temporal order.
- Keep sessions isolated and independently observable.

## Non-goals

- Audio format transcoding beyond 16 kHz mono 16-bit PCM. Clients are expected to send audio in this format or transcode before sending.
- Speaker enrollment or speaker naming. The pipeline emits raw embeddings; matching/labeling is the responsibility of upstream services.
- Video or non-audio media.

## High-level architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Audio Pipeline Service                          │
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────────┐   │
│  │   Ingress    │───▶│   Session    │───▶│  Per-session ring buffer +   │   │
│  │  (WebSocket) │    │   manager    │    │  sample clock                │   │
│  └──────────────┘    └──────────────┘    └──────────────────────────────┘   │
│                                                   │                          │
│                                                   ▼                          │
│                                          ┌──────────────┐                    │
│                                          │In-process VAD│                    │
│                                          │ (silero-vad) │                    │
│                                          └──────┬───────┘                    │
│                                                 │                            │
│                                                 ▼                            │
│                                         [speech segment]                     │
│                                                 │                            │
│                    ┌────────────────────────────┼────────────────────────┐   │
│                    │                            │                        │   │
│                    ▼                            ▼                        ▼   │
│             ┌─────────────┐            ┌─────────────────┐      ┌──────────┐ │
│             │   Whisper   │            │  speaker-id     │      │ Segment  │ │
│             │(OpenAI API) │            │  (HTTP client)  │      │ combiner │ │
│             └──────┬──────┘            └────────┬────────┘      └────┬─────┘ │
│                    │                            │                    │      │
│                    └──────────────┬─────────────┘                    │      │
│                                   ▼                                  ▼      │
│                            [aligned segment result]                          │
│                                   │                                          │
│                                   ▼                                          │
│                            ┌─────────────┐                                   │
│                            │   Upstream  │                                   │
│                            │   sender    │                                   │
│                            └─────────────┘                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Ingress / transport

Responsible for accepting raw audio bytes and assigning them to a session.

**Candidate protocols:**

| Protocol | Best for | Concerns |
|---|---|---|
| WebSocket | Long-lived real-time sessions, bidirectional control | Load balancing, reconnection handling |
| HTTPS chunked POST | Simple HTTP clients and infra | Half-duplex; awkward for server→client events |
| WebRTC | Lowest latency, browser clients | Significant complexity, likely overkill |

**Proposed default:** WebSocket.

A WebSocket connection maps to exactly one session. Each binary message is a chunk of 16-bit PCM audio. The first message may optionally carry a JSON session descriptor (sample rate confirmation, language hint, etc.).

The transport layer writes chunks into a per-session channel and does not interpret audio content.

### 2. Session manager

- Creates a new session when a transport connection is established.
- Tears down the session and releases resources when the connection closes.
- Tracks session metadata: ID, start time, sample clock offset, configuration.
- Ensures isolation between sessions.

### 3. Audio buffer and sample clock

Each session maintains a ring buffer of raw PCM samples. As chunks arrive, they are appended and the sample clock is advanced. The clock is measured in samples since session start; converting to milliseconds is trivial at 16 kHz (`ms = samples / 16`).

The buffer retains enough history to:

- Feed the VAD a continuous sliding window.
- Reconstruct any speech segment that the VAD reports.
- Handle small delays if one model finishes before the other.

### 4. Voice Activity Detector (VAD)

The VAD is an in-process component of the stream router. It runs continuously on each session's audio stream and emits speech segments as `[start_sample, end_sample]` ranges.

Keeping the VAD inside the pipeline is intentional: it filters non-speech audio before any network round-trip to Whisper or `speaker-id`, minimizing latency and downstream load. Every audio byte passes through the VAD locally; only detected speech segments leave the service.

**Candidate implementations:**

| Option | Notes |
|---|---|
| silero-vad via `ort` | High accuracy, widely used, emits frame probabilities |
| webrtc-vad | Fast and lightweight, C bindings, less robust in noise |
| Whisper-based segmentation | No extra model, but slower and coarser boundaries |

**Proposed default:** silero-vad via `ort`.

The VAD should be wrapped in a trait so it can be swapped or mocked in tests.

**Future consideration:** In the long term, the VAD could be pushed to the client (e.g., a browser extension or native SDK) so that only detected speech is sent over the network. That would further reduce bandwidth and server-side load. For the current design, the VAD remains server-side to keep client requirements minimal.

### 5. Whisper ASR

Produces a transcript for each speech segment, ideally with word-level timestamps.

**Decision:** Whisper runs outside the pipeline as a containerized service exposing the OpenAI-compatible transcription API (e.g., `faster-whisper`, `whisper-asr-webservice`, or similar). The pipeline calls it over HTTP.

This keeps model binaries and weights out of the pipeline service. The only model loaded directly into the pipeline is the VAD.

**Request flow:**

1. Convert the detected speech segment from PCM to a format the container accepts (WAV or FLAC).
2. POST to the container's `/v1/audio/transcriptions` endpoint with:
   - `model`: configured model name
   - `response_format`: `verbose_json` (for word-level timestamps)
   - `timestamp_granularities[]`: `word`
   - Optional `language` hint
3. Parse the response and adjust word timestamps by the segment's `start_sample` offset.

**Open questions:**

- Which container image and model size (`tiny`, `base`, `small`, `medium`, `large-v3`)?
- Local-only deployment or remote OpenAI-compatible endpoint?
- Will the container accept raw PCM directly, or must we wrap it as WAV/FLAC?
- Required `Authorization` header / API key handling.

### 6. speaker-id client

The existing `speaker-id` service exposes:

```
POST /embed
Content-Type: audio/L16;rate=16000

<raw 16-bit PCM bytes, max 3 seconds>
```

Response:

```json
{
  "embedding": [128 f32 values]
}
```

**Integration options:**

| Option | Pros | Cons |
|---|---|---|
| HTTP client (`reqwest`) | No changes to `speaker-id`, loose coupling | Extra network hop and serialization |
| Rust library dependency | Lower latency, simpler deployment | Tight coupling, requires exposing `SpeakerModel` as a library |

**Proposed default:** HTTP client via `reqwest`.

The latency overhead is small compared to inference time, and the loose coupling lets `speaker-id` evolve independently.

### 7. Segment combiner

Waits for both Whisper and `speaker-id` to complete for a given segment, then produces a combined result.

Combined payload shape (illustrative):

```json
{
  "session_id": "uuid",
  "segment": {
    "start_ms": 1250,
    "end_ms": 4320
  },
  "transcript": {
    "text": "hello world",
    "words": [
      {"text": "hello", "start_ms": 1280, "end_ms": 1890},
      {"text": "world", "start_ms": 1950, "end_ms": 2340}
    ]
  },
  "speaker": {
    "embedding": [0.001, -0.002, 0.015, "..."]
  }
}
```

If one model fails, the combiner decides whether to:

- Drop the segment and log an error.
- Forward a partial result (transcript only or embedding only).
- Retry a fixed number of times.

This behavior should be configurable per session or globally.

### 8. Upstream sender

Sends combined payloads to the configured upstream service.

**Open decisions:**

- Protocol: HTTP POST, WebSocket, or gRPC.
- Payload schema finalization.
- Authentication method.
- Ordering guarantees: strict FIFO per session, or allow out-of-order with sequence numbers.
- Batching: one payload per segment, or micro-batched.

Until these are decided, the sender should be implemented behind a trait with a mock/test sink as the default.

## Data flow

1. Client opens a WebSocket connection.
2. Session manager creates a session with a unique ID and starts the pipeline task.
3. Client sends binary audio chunks.
4. Each chunk is appended to the session's ring buffer and sample clock.
5. The in-process VAD consumes buffered audio, discards non-speech, and reports speech segments.
6. On segment completion:
   - Extract the PCM byte range from the ring buffer.
   - Encode the segment for Whisper (e.g., WAV/FLAC) and POST to the Whisper container.
   - Send the raw PCM segment to `speaker-id` via HTTP.
   - Wait for both via `tokio::join!` or equivalent.
7. Combiner adjusts Whisper timestamps and merges results.
8. Sender forwards the combined payload upstream.
9. When the connection closes, the session drains in-flight segments, then exits.

## Timestamp alignment

All internal timestamps are derived from a single per-session sample clock. The VAD segment bounds are the source of truth. Whisper word timestamps are shifted by the segment start offset. The speaker embedding is tagged with the full segment interval.

This guarantees that transcript words and speaker identity refer to the same audio interval even if the two models return at different times.

## Concurrency model

- One async task per session.
- `speaker-id` already uses `tokio::task::spawn_blocking` internally; we call it directly from the session task.
- Whisper is invoked via HTTP and is fully async.
- VAD inference runs in-process and may use `spawn_blocking` depending on the `ort` integration.
- In-flight segments can be processed concurrently, but results for a single session should be emitted in chronological segment order unless the upstream sender explicitly supports reordering.
- Shared model state (VAD model only) is loaded once at startup and shared across sessions.

## Failure handling

| Failure | Handling |
|---|---|
| Client disconnects | Drain in-flight segments, then clean up session state. |
| VAD error | Log and skip the offending window; do not crash the session. |
| Whisper error | Optionally retry once, then emit a partial result or drop the segment. |
| `speaker-id` error | Optionally retry once, then emit a partial result or drop the segment. |
| Upstream unreachable | Buffer a bounded number of results, then drop oldest and log. |

## Configuration

Configuration should be loadable from a TOML file and overridden by environment variables, following the pattern used in `speaker-id`.

Key settings:

- `server.bind_host` / `server.bind_port`
- `vad.model_path` and frame parameters
- `whisper.url`, `whisper.api_key`, `whisper.model`, `whisper.language`, `whisper.timeout_ms`
- `speaker_id.url`
- `upstream.url`, protocol, auth, timeout, batching
- `session.ring_buffer_seconds`, `session.max_inflight_segments`
- Logging and telemetry

## Security considerations

- TLS termination for WebSocket/HTTP ingress.
- Authentication/authorization for clients and upstream (method TBD).
- No persistent storage of audio or embeddings unless explicitly configured.
- Input size limits on individual chunks and total ring buffer.

## Observability

- Structured logging per session.
- Metrics:
  - Active sessions
  - Audio bytes received per session
  - VAD segments detected
  - Whisper latency and error rate
  - `speaker-id` latency and error rate
  - Upstream send latency and error rate
  - End-to-end segment latency

## Open questions / decisions

1. **Ingress protocol:** WebSocket (proposed), HTTPS chunked POST, or WebRTC?
2. **Client types:** Browser, mobile, server-to-server, or all three?
3. **Upstream protocol and schema:** HTTP, WebSocket, or gRPC? What is the exact payload shape and auth method?
4. **Ordering:** Must upstream payloads be strictly ordered per session?
5. **Partial results:** Should transcript-only or embedding-only segments ever be sent upstream?
6. **Language handling:** Is the language fixed, per-session configurable, or auto-detected?
7. **Whisper container:** Which image (e.g., `faster-whisper`, `whisper-asr-webservice`) and model size? Local container or remote endpoint?
8. **Whisper input format:** Can the container accept raw PCM, or do we encode to WAV/FLAC?
9. **Deployment:** Single-node or multi-node? If multi-node, how are sessions pinned?

## Proposed milestones

1. **Scaffold** the Rust project and CI/build configuration.
2. **Implement session core:** ring buffer, sample clock, and VAD trait with a mock VAD.
3. **Add ingress:** WebSocket transport and session lifecycle.
4. **Integrate VAD:** silero-vad via `ort`.
5. **Integrate Whisper:** OpenAI API client to external Whisper container with segment-level and word-level timestamps.
6. **Integrate speaker-id:** HTTP client to `POST /embed`.
7. **Implement combiner and upstream sender trait** with a test sink.
8. **Add configuration, logging, metrics, and graceful shutdown.**
9. **Finalize upstream protocol and auth**, then implement the real sender.
10. **Load testing and latency tuning.**

## Dependencies (proposed)

- `tokio` — async runtime.
- `axum` — HTTP/WebSocket server.
- `ort` — ONNX runtime for silero-vad.
- `reqwest` — HTTP client for Whisper, `speaker-id`, and upstream.
- `serde` / `serde_json` — configuration and payloads.
- `tracing` — structured logging.
- `uuid` — session identifiers.
- WAV/FLAC encoder for Whisper segments (e.g., `hound` for WAV).

## Stage 0 validation

To validate the core loop before integrating real services, the project can run with mock implementations:

```toml
[dev]
use_mocks = true
```

With `use_mocks = true`, the pipeline uses:

- Mock VAD (energy-based).
- Mock Whisper client.
- Mock `speaker-id` client.
- Mock upstream sender.

Run the validation tests:

```bash
cargo test
```

This exercises:

- WebSocket ingress.
- Session lifecycle.
- Ring buffer indexing.
- VAD segment detection.
- Parallel Whisper + speaker-id dispatch.
- Segment combining and upstream send.

## Stage 1: Whisper integration

The pipeline uses `docker-whisper` as the ASR backend via its OpenAI-compatible `POST /v1/audio/transcriptions` endpoint.

Run `docker-whisper` locally:

```bash
docker run \
  --name whisper \
  --restart=always \
  -v whisper-data:/var/lib/whisper \
  -p 9000:9000 \
  -d hwdsl2/whisper-server
```

The default `WHISPER_URL` is `http://127.0.0.1:9000/v1`.

To test against a running instance:

```bash
WHISPER_TEST_URL=http://127.0.0.1:9000/v1 cargo test --test whisper_integration
```

If the container is not running, the test skips gracefully.

## Stage 2: Speaker identity, agent filtering, and enrollment

For each speech segment:

1. `speaker-id` extracts a 128-dim embedding.
2. `ai-memory` vector search finds the closest known voice profile.
3. If the best match is within `SPEAKER_MATCH_THRESHOLD`, that `speaker_id` is reused.
4. If no match exists, a new user profile is created.
5. If the matched speaker has `role: "agent"`, the segment is dropped before reaching upstream.

### Agent enrollment

`POST /enroll/agent` accepts text, synthesizes it via the TTS service (`http://riptide.local:8000` by default), resamples the 24 kHz output to 16 kHz, runs it through `speaker-id`, and stores the embedding in `ai-memory` with `role: "agent"`.

Example:

```bash
curl -X POST http://127.0.0.1:3000/enroll/agent \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, I am the assistant.", "label": "agent-default"}'
```

### Required services

When running under Docker Compose, use the service names as hostnames:

- `speaker-id` at `http://speaker-id:3001`
- `ai-memory` (PostgreSQL + pgvector) at `http://ai-memory:3000`
- TTS service at `http://host.docker.internal:8000` by default (override `TTS_URL` in `docker-compose.yml` or `.env`)

For local development outside Compose, the defaults are `127.0.0.1` ports:

- `speaker-id` at `http://127.0.0.1:3001`
- `ai-memory` at `http://127.0.0.1:3000`
- TTS service at `http://127.0.0.1:8000` (or `http://riptide.local:8000`)

### Conditional integration tests

```bash
# Test ai-memory voice profile lifecycle
AI_MEMORY_TEST_URL=http://127.0.0.1:3000 cargo test --test ai_memory_integration
```

When running tests against the Compose stack, point them at the exposed ports or run the tests from within the `audio-pipeline` container.

## Related repositories

- `voice-stack/speaker-id` — speaker embedding service (now in this workspace).
