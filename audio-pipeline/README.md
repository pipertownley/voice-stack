# audio-pipeline

The WebSocket entry point for audio. A client opens one socket per conversation
and streams microphone PCM in; this service runs VAD, sends completed speech
segments to Whisper and the voice-identity service, applies session policy,
forwards the turn to the agent, and streams synthesized speech back down the
same socket. It orchestrates and owns no model except Silero VAD (baked into
the image at `/app/silero_vad.onnx`).

Everything below was observed against the live stack unless marked otherwise.
No microphone was involved — see the last section.

## The WebSocket protocol

Connect to `GET /ws?session_id=<uuid>`, optionally `&agent_id=<profile-id>`.

`session_id` is required and must parse as a UUID; anything else is a `400` and
the socket never upgrades. An `agent_id` the agent service doesn't know is also
a `400` — the profile is fetched from `GET {UPSTREAM_URL}/profiles/{id}` before
the upgrade. Omit it to let the agent pick its default. A profile's `voice`
replaces `TTS_VOICE` for that session.

**Client → server.** Binary frames are the audio: mono, 16-bit signed
little-endian PCM at `VAD_SAMPLE_RATE` (16 kHz). No handshake, no negotiation —
just start sending. Frames over 2 MiB are dropped, as are odd-length frames.
512 samples (32 ms) per frame works well. Text frames are JSON tagged by `type`:

- `{"type":"pause"}` — cancels the in-flight turn, discards pending results,
  stops audio, replies `{"type":"interrupt"}`. Audio is ignored until resumed.
- `{"type":"resume"}` — resumes and resets VAD speech tracking.
- `{"type":"set_agent_config","thinking_enabled":bool,"reasoning_effort":str}` —
  both optional, applied from the next turn, forwarded to the agent as
  `X-Thinking-Enabled` / `X-Reasoning-Effort`.

An unrecognized message is logged as a warning and ignored; the client gets no
reply and no error. Ping is answered with Pong.

**Server → client.** Binary frames are reply audio: **24 kHz** 16-bit LE PCM —
note the rate differs from input. Text frames:

| Message | Meaning |
|---|---|
| `{"type":"user_transcript","speaker_label":str\|null,"text":…,"latency_ms":…,"asr_ms":…,"speaker_id_ms":…,"speaker_match_ms":…}` | A turn was accepted. `speaker_label` is `null` for an unrecognized voice. |
| `{"type":"interrupt"}` | Drop buffered audio and reset your player. |
| `{"type":"agent_delta","text":…,"gen":N}` | Incremental agent text. |
| `{"type":"tts_start","sample_rate":24000,"gen":N}` | Speech for generation N begins. Exactly one per generation. |
| `{"type":"tts_first_byte","elapsed_ms":…,"gen":N}` | Timing only. |
| `{"type":"agent_response","text":…,"thinking":…,"tool_calls":[…],"latency_ms":…,"total_ms":…}` | The finished turn; `thinking`/`tool_calls` omitted when absent. |
| `{"type":"tts_end","gen":N}` | Speech for generation N is complete. |
| `{"type":"error","source":…,"message":…}` | Only if `PIPELINE_FORWARD_ERRORS=true` — unset in compose, so in practice never. |

`gen` is a per-session turn counter. Output from a stale generation is dropped
before it reaches the socket, so a late delta from an interrupted turn never
lands.

### The sequence

One real turn, 2.3 s of speech in:

```
 3562ms  user_transcript    text, asr_ms=298, speaker_id_ms=218
 3562ms  interrupt
 4213ms  agent_delta        "It"          <- first delta
 4213ms  tts_start          sample_rate 24000, gen 1
 5536ms  tts_first_byte     elapsed_ms 1040
 5536ms  <binary>           12446 bytes of 24 kHz PCM
   …     agent_delta / <binary> interleaved
 4731ms  agent_response     full text + tool_calls
 7656ms  tts_end            gen 1
```

Three things surprise people. `interrupt` arrives on **every** accepted turn,
not just barge-in — it is the pipeline voiding the previous turn. `tts_start`
arrives *after* the first `agent_delta`, not before: the speech pipe is created
lazily on the first delta. And `agent_response` can land before the last audio
and before `tts_end` — treat `tts_end` as end-of-turn, not `agent_response`.

**After a `pause` there is no `tts_end`.** The generation bumps and stale TTS
output is dropped, `tts_end` included. A client blocking on it waits forever.

## A turn, end to end

Audio → Silero VAD → on a completed segment, **Whisper and speaker-id run in
parallel** (`POST {WHISPER_URL}/audio/transcriptions`, `POST {SPEAKER_ID_URL}/identify`)
→ the turn waits for **both** → session policy → `user_transcript` → `POST {UPSTREAM_URL}`
→ NDJSON deltas → a sentence chunker splits them → each sentence goes to
`POST {TTS_URL}/v1/audio/speech` sequentially → 24 kHz PCM back to the client.

Observed: ASR ~300 ms, speaker-id ~200–225 ms (concurrent, ~330 ms total), first
agent delta ~650 ms after the transcript, first audio ~800–1040 ms after `tts_start`.

The turn ends after `VAD_MIN_SILENCE_DURATION_MS` (800) of silence, and that
trailing silence is **included in the segment**. Measured: 0.80 s of speech →
1600 ms segment; 2.32 s → 3008 ms; 3.52 s → 4160 ms. Every segment Whisper
transcribes carries ~0.6–0.8 s of silence you pay for.

## Session policy

**Speaker stickiness** — the current speaker's id rides on `/identify` as an
`X-Current-Speaker` continuity hint. The service's verdict is authoritative. When
the reply carries `resolved_from` (a provisional participant turned out to be
someone known), the pipeline fires a memory merge in the background.

**Echo drop** — if `/identify` returns `role: "agent"`, the segment is discarded
and VAD reset so the assistant doesn't hear itself. **I could not verify this.**
My probe audio *was* TTS voice `spanish_female_01` — the name of an enrolled
agent speaker — and it still came back `role: User, verdict: new`.

**Minimum turn** — `SESSION_MIN_TURN_WORDS` (2) and `SESSION_MIN_TURN_DURATION_MS`
(500). Verified: "Absolutely." (1 word) was rejected with `ignoring short/filler
user turn` and no `user_transcript` was sent. Word count does all the work.

The duration gate **cannot fire at the current config, but it is not dead code** —
it is dormant, and the distinction matters if you are tempted to delete it. In
`silero.rs`, a segment triggers once `silence_samples >= min_silence_samples`
(12800 = 800 ms) and its `end` resolves to the chunk end, so all that silence lies
inside `[start, end]` and every segment is `>= VAD_MIN_SILENCE_DURATION_MS` long.
At 800 ms that is always over the 500 ms floor. Drop `VAD_MIN_SILENCE_DURATION_MS`
below 500 and the gate starts firing — at VAD=200 segments of 608 ms were
observed. It is a safety net for a config you don't currently run, so it stays.
Confirmed empirically: zero `ignoring short/filler user turn` lines attributable
to duration across every run.

The gate runs **after** ASR and speaker-id. A rejected filler turn has already
paid for a Whisper call, an identify call, and — since identify creates a
provisional speaker for an unknown voice — a new row in the identity store.

## The latency budget

Measured end-to-end, n=18 turns at the committed config: **median 2712 ms** from
end-of-speech to first audio byte (range 2594–3911, sd 446). Read this before
touching a knob — most of them cost nothing, and tuning them by feel is how the
current values got here.

| Stage | Median | Range | Notes |
|---|---|---|---|
| VAD silence wait | **806 ms** | 804–810 (sd **2**) | Serial. The most deterministic thing in the system. |
| ASR ∥ speaker-id | **269 ms** | 237–610 | Serial block; the two run in parallel and join cleanly (0–1 ms overhead). |
| ├ ASR | 263 ms | 237–335 | The laggard in 16/18 turns. |
| └ speaker-id | 104 ms | 86–610 | Contributed **0 ms excess** in 16/18 turns — effectively free. |
| Agent / LLM TTFT | **756 ms** | 657–1119 | Serial. External (DeepSeek). |
| TTS TTFB | **894 ms** | 736–2085 | Serial. External. Decomposes as chunker wait 154 ms → POST→200 98 ms → 200→first byte 662 ms. |

The stages sum to 2725 ms ≈ the 2712 median, so nothing significant is hiding.

**There is no dominant term.** TTS (33%), VAD (30%) and the LLM (28%) are three
comparable costs. What is true is narrower: **VAD is the largest term you
control**, and it dwarfs the knobs people actually reach for, because those cost
zero:

- `TTS_INITIAL_BUFFER_MS` — **0 ms**, structurally. `max(initial, flush)` and
  150 < 200.
- `TTS_FLUSH_MS` — **0 ms** on first audio, empirically. The TTS server's first
  chunks arrive in a burst (8186 bytes at 706.9 ms, 6288 more at 707.1 ms), so
  the threshold is met before any wall-clock passes. Replay with flush=0 and
  flush=200 both give 707 ms. It still governs steady-state chunk size.
- `SESSION_MIN_TURN_DURATION_MS` — **0 ms**; it cannot fire (see Session policy).

**Lowering VAD is real but not free.** Causality is proven by varying it
(800→806, 400→426, 200→250 ms). But on an utterance with natural hesitation —
"Well, hmm, let me think… what is the weather like today" — 800 ms captured it
whole 3/3, **400 ms severed it 4/4** at "let me think.", and 200 ms severed it
3/3. The pause after "think…" alone exceeds 400 ms. Shortening it also buys no
second-order ASR win: at VAD=400 ASR did not measurably speed up despite 400 ms
less silence to chew (Whisper appears to pad regardless).

The one live TTS knob is `TTS_INITIAL_CODEC_CHUNK_FRAMES` (10): dropping to 1
saves ~100 ms but generation then runs *slower than realtime* (6871 ms for
2880 ms of audio) — guaranteed stutter. 4 is marginal at 1.1×. **10 is a
defensible choice.**

Caveat: measured with synthetic TTS speech and a −62 dBFS noise floor, not a real
room. The VAD tradeoff on real hesitation distributions is unpriced.

## `UPSTREAM_STREAMING`

It only controls whether the agent request carries `Accept: application/x-ndjson`.
What happens next is decided by the **response's** `Content-Type`, not the flag.
Calling the agent directly: with the header → `content-type: application/x-ndjson`,
one JSON object per line (`{"type":"delta",…}` then `{"type":"final",…}`); without
→ `content-type: application/json` and a single `{"text":…,"thinking":…,"tool_calls":…}`.
Either shape is handled, so a non-streaming agent works unchanged. The cost of
turning it off is latency: one `final` event, no deltas, so TTS cannot start until
the whole generation finishes.

## HTTP endpoints

| Endpoint | Behavior |
|---|---|
| `GET /health` | `{"status":"ok","whisper_url":…,"speaker_id_url":…}`. Reports configured URLs and **probes nothing** — two calls produced zero outgoing requests. It says `ok` regardless of whether Whisper is reachable. |
| `POST /enroll/agent` | `{"text","label"}` — synthesizes via TTS, enrolls the result as an agent voice. |
| `POST /enroll/user` | Raw 16 kHz PCM body, name via `X-Speaker-Label` (default `user`). Odd-length body → `400 {"error":"PCM data length must be even"}`. |
| `POST /speakers/set-label` | `{"speaker_id","label"}` → `{"ok":true,"speaker_id":…,"merged":bool}`. Malformed → `422`. |

`set-label` deserves care: labeling with a name that already exists **merges**,
and the returned `speaker_id` is then the *canonical* id, **not the one you
posted**. Observed both branches — a fresh label returned `merged:false` with the
same id; reusing it returned `merged:true` with a different one. On merge it also
moves the memories and posts the name to memory-service as `user_name` (stored
there as a profile attribute, not a fact); if that half fails it returns `500`,
and retrying the whole call is safe.

## Configuration

Env vars override an optional TOML at `CONFIG_PATH` (default `config.toml`, which
doesn't exist — so in compose it is env vars and defaults only). Unparseable
values are warned about on stderr and ignored, leaving the default.

| Var | Compose | What changing it costs |
|---|---|---|
| `LOG_LEVEL` | `debug` | `debug` logs every audio chunk and VAD frame — noisy, but it is how you see a turn. `LOG_DIRECTORY` adds file output. |
| `VAD_SAMPLE_RATE` | (16000) | The rate clients must send. Silero supports only 8 kHz or 16 kHz (code rejects others; untested). |
| `VAD_THRESHOLD` | (0.5) | Speech probability cutoff. Lower = more false speech. |
| `VAD_MIN_SILENCE_DURATION_MS` | `800` | The turn-end delay — felt directly as latency, and added to every segment Whisper sees. |
| `VAD_AUDIO_IN_RING_MS` | (30000) | Ring buffer for segment audio. Too small and long segments die with `segment audio dropped from ring buffer`. |
| `WHISPER_URL` / `_API_KEY` / `_MODEL` | `http://riptide.local:9000/v1`, `whisper-local`, `large-v3-turbo` | External. `WHISPER_LANGUAGE` forces a language (unset = autodetect). |
| `UPSTREAM_URL` | `http://agent:3003` | Posted to **as-is**; no path appended. |
| `UPSTREAM_TIMEOUT_MS` | `60000` | Covers the whole streamed body, i.e. full LLM generation. |
| `UPSTREAM_STREAMING` | `true` | See above. Off = no incremental speech. |
| `TTS_URL` / `TTS_VOICE` | `http://riptide.local:8000`, `spanish_female_01` | An `agent_id` profile's voice overrides `TTS_VOICE` per session. |
| `TTS_MAX_NEW_TOKENS` | `4096` | Caps generation length per sentence. |
| `TTS_FLUSH_MS` | `200` | Audio buffers to `24000·2·ms/1000` bytes (9600) before each send. `0` sends every chunk immediately — lowest latency, most frames. |
| `TTS_INITIAL_BUFFER_MS` | `150` | Buffer before the *first* send only — but the threshold is `max(initial, flush)`, so at `150 < 200` **this does nothing**. It only bites above `TTS_FLUSH_MS`. |
| `TTS_SENTENCE_MIN_CHARS` / `_MAX_CHARS` | (20 / 400) | Chunks under min merge into the next sentence; unterminated text over max is hard-split. Smaller min = faster first audio, choppier speech. |
| `SESSION_MIN_TURN_WORDS` | `2` | The filler filter that actually fires. |
| `SESSION_MIN_TURN_DURATION_MS` | `500` | Dormant: cannot fire while `VAD_MIN_SILENCE_DURATION_MS` (800) exceeds it. Wakes up if VAD drops below 500. |
| `PIPELINE_FORWARD_ERRORS` | (unset → false) | Whether `error` frames reach the client. |
| `DEV_USE_MOCKS` | `false` | Swaps VAD, Whisper, identity, and the agent for mocks. |

Plain plumbing, rarely touched: `SERVER_HOST`/`SERVER_PORT` (`0.0.0.0`/`3002`),
`SPEAKER_ID_URL`, `AI_MEMORY_URL`/`AI_MEMORY_AGENT_ID`, `VAD_MODEL_PATH`,
`VAD_MIN_SPEECH_DURATION_MS` (250), `TTS_INITIAL_CODEC_CHUNK_FRAMES` (passed
through to the TTS server), `*_TIMEOUT_MS` for whisper/speaker-id/ai-memory.

## `src/ai_memory/`

Not a crate, and **not** the deleted Rust `ai-memory` service (removed in
`1c881e6`). It is a single-file HTTP client for the Python memory service — the
compose service *named* `ai-memory` on port 3000, source in `memory-service/`.
Exactly two methods, `merge_speakers` and `upsert_memory`, used in exactly two
places: `set-label`, and the session loop when identify returns `resolved_from`.

The pipeline **never writes conversation turns to memory**. The agent does that.

## Tests

`cargo test -p audio-pipeline` is hermetic: every test either is pure or spawns
its own mock server on an ephemeral port. It touches no live service and writes
to no graph.

The two tests that need real services are `#[ignore]`d, and run deliberately:

```bash
docker compose up -d
cargo test -p audio-pipeline -- --ignored
```

Both used to lie. They probed a default URL, printed `… skipping`, returned, and
were counted as **passed** — `test_docker_whisper_transcription` had never
transcribed a syllable, because its default `127.0.0.1:9000` is not where Whisper
lives and nothing ever listened there. Meanwhile `ai_memory_integration` *did*
reach ai-memory and left an `integration-test` `User` in the real graph on every
run; five accumulated in a live database before anyone looked.

Now an unreachable service is a **failure** — you asked for the test by name, so
"could not run" is not a pass — and a skip is reported as `ignored` with its
reason. They are worth running: they are the only un-faked proof that these
endpoints exist and accept our payloads, which no mock can give you.

`ai_memory_integration` still writes one `User` per deliberate run and cannot
clean up (memory-service exposes no delete). Remove them with:

```cypher
MATCH (u:User) WHERE u.attributes_json CONTAINS 'integration-test' DETACH DELETE u
```

## What is not covered here

Real microphone input. Every observation above was driven by feeding
TTS-synthesized speech, resampled 24 kHz → 16 kHz, into the socket. That
exercises VAD, ASR, identity, the agent, and TTS for real, but it is not a
microphone: no room noise, no clipping, no barge-in over live playback. Echo
drop in particular is unverified.

To reproduce: `POST {TTS_URL}/v1/audio/speech` with
`{"input":"…","voice":"…","stream":true,"response_format":"pcm"}` returns 24 kHz
PCM. Resample to 16 kHz, stream it to `/ws?session_id=<uuid>` in 512-sample
frames at wall-clock rate, then send ~1.6 s of zeros to trip the VAD.
