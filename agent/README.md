# agent

The LLM turn-taker. `audio-pipeline` sends it a transcript segment over HTTP, it
decides what to say (calling tools as needed), and returns text to be spoken. It
holds per-session history in memory and talks to `memory` (long-term memory)
and `audio-pipeline` (speaker labelling). Port 3003. Everything below was checked
against the running stack; where a claim is unverified it says so.

## Driving a turn without audio

The most useful thing in this file. No microphone, no WebSocket:

```bash
curl -s localhost:3003/ -H 'Content-Type: application/json' -d '{
  "session_id":"probe","speaker_id":"<uuid>","speaker_label":"Piper",
  "transcript":{"text":"I work as a plumber."}}'
```

You get back `{"text": ..., "thinking": ..., "tool_calls": ...}`. `tool_calls`
shows exactly which tools ran and what each returned — the fastest way to see
what the model actually did. `docker compose logs agent` shows the same plus LLM
timings. Use a throwaway, obviously-namespaced `speaker_id`: turns are saved to
Neo4j asynchronously, so probing leaves real nodes behind. Clean them up.

Tests run locally, not in the container (`.dockerignore` excludes them):

```bash
cd agent && .venv/bin/python -m pytest tests/ -q     # 118 passing
```

## Endpoints

`POST /` — the turn endpoint. Body requires `session_id`, `speaker_id`, and
`transcript`; `speaker_label` is optional. A missing required field is a 422.
`transcript` is a free-form dict — `{}` is accepted and treated as empty text.

`POST /close` — ends a session and drops its history. It takes the same body shape
as `/`, so a bare `{"session_id":"x"}` is a 422; pass a dummy `speaker_id` and
`transcript` too. `GET /health` returns `{"text":"ok"}`. `GET /profiles` and
`GET /profiles/{id}` list and detail; detail adds the fully-assembled `prompt`,
model, and thinking settings, and 404s on an unknown id.

Request headers that change behavior on `POST /`:

- `X-Agent-Profile` — pick a profile by id. An **unknown id silently falls back to
  the default profile** and returns 200. No error, no warning.
- `Accept: application/x-ndjson` — opt into streaming (see below).
- `X-Thinking-Enabled: true` / `X-Reasoning-Effort` — override the profile's
  reasoning settings; the reply then carries a populated `thinking` field.
  Thinking enabled without an effort defaults to `high`.
- `X-Session-ID` / `X-Turn-ID` — trace ids stamped on every log line for the
  request. These come *only* from the headers; the body's `session_id` does not
  populate the `session_id` log field, which is why it often reads `""`.

## Tools

Five, all defined in `tools.py`. The model gets nothing automatically — every one
of these is something it must decide to call.

- `get_current_time` — local date/time (`Thursday, 2026-07-16 15:22 MDT`). Exists
  because the system prompt deliberately carries only the date.
- `remember_about_speaker(key, content, category)` — the **only** way anything
  durable about a speaker is stored. Refuses `key: user_name`, redirecting to
  `set_speaker_name`. `category: "fact"` sets a profile attribute and replaces
  the previous value (so corrections work); `"preference"` appends.
- `recall_about_speaker()` — the speaker's stored name, profile, and preferences.
- `recall_topic(query)` — semantic search over that speaker's past turns,
  **across all past sessions**, not just the current one.
- `set_speaker_name(name)` — labels the speaker via `audio-pipeline`, which owns
  voice identity. Only offered when the speaker is unknown (see below).

Tools never raise. On failure they hand the error to the model as an ordinary
string, and the model usually carries on as if nothing happened: naming a speaker
whose `speaker_id` is not a UUID known to voice-identity returns
`failed to set name: ... 422 ...`, and the agent still replied "Nice to meet you,
Probefellow!" The failure is invisible unless you read `tool_calls`.

## Context assembly

`llm/history.py` builds what the model sees. `build_instructions` makes the system
message (`Today's date is <date>.` + the profile prompt), `build_history` turns
session turns into pydantic-ai messages, and `build_prompt` renders the current
turn. History user turns render as
`[2026-07-16 15:22] [Probe]: hello`; the current turn is `[Probe]: <text>` with no
timestamp. Assistant turns are added bare — no timestamp prefix — because a model
mirrors the format of what it's replying to and will otherwise speak timestamps
out loud. Only the date rides the prompt, for that reason plus cache stability.

**Stored memory is never injected.** `build_history` takes no memory service and
has no memory parameter — its only argument is `turns`. A speaker with
`works_as: plumber in Fort Collins` in the graph produces a message list
containing "plumber" nowhere. The model reaches long-term memory only by calling
`recall_about_speaker` or `recall_topic`. This is a design decision, not a gap.

## Profiles

Profiles live in `agents/`: `agents.yaml` sets `default_profile` and the
deployment-wide `stream` / thinking defaults, and each subdirectory is one profile
(`agent.yaml` for config + `AGENT.md` for the prompt). Today: `general` (default)
and `spanish_tutor`. A directory starting with `_` is not a profile.

`AGENT.md` supports includes: a line that is just `@TOOLS.md` is replaced with that
file's contents, resolved from the profile directory first, then `agents/_shared/`.
Both profiles pull in `_shared/TOOLS.md` this way — that's where the memory and
speaker-identity instructions live. `GET /profiles/{id}` returns the prompt
post-include, the honest way to see what the model was told.

`allowed_tools` decides what the model is offered, in `_prepare_tools`
(`llm/agent.py`), which runs on every step of every turn. Restricting a profile to
`["get_current_time"]` offers exactly that one. Omit `allowed_tools` (or set it
null) and the profile gets all eight. Separately, `set_speaker_name` is withdrawn
whenever the speaker is already named: `speaker_label: "Probe"` is offered seven
tools, `"Unknown"` or no label all eight. A model that names a tool it was not
offered gets a retry prompt back from pydantic-ai rather than an execution, and
`set_speaker_name` refuses on its own when there is no speaker id.

The added general-purpose tools are `search_web`, `fetch_web_page`, and
`manage_notes`. Web search uses DuckDuckGo's keyless HTML endpoint. Page fetches
accept public HTTP(S) URLs, reject local/private addresses, cap response size,
and convert HTML to Markdown. Notes are shared Markdown files rooted at
`NOTES_DIR` (`notes/` locally and `/data/notes` in Compose); the Compose volume
keeps them across container replacement.

`allowed_skills` and `allowed_mcps` parse and are returned by the API, but no
skills or MCP runtime exists; they have no effect on the tools offered, and the
service logs a warning at startup if a profile sets them.

## Streaming and sessions

Streaming requires *both* `stream: true` (on by default, from `agents.yaml`) and
`Accept: application/x-ndjson`; a plain POST gets a single JSON object even though
streaming is enabled. The stream is newline-delimited JSON: zero or more
`{"type":"delta"}`, any `{"type":"tool_call"}`, then exactly one `{"type":"final"}`.
Either way the turn is recorded before `final` is emitted, so a client that hangs
up mid-stream still gets its turn saved. Gotcha: if the model emits text *before*
calling a tool, that text is already on the wire and gets concatenated with the
post-tool text — a real response read `Let me check the exact time.It's currently
3:27 PM...`, missing space and all. The service logs a warning when it happens.

History is per `session_id`, in process memory only — nothing survives a restart.
It ends on `/close` or after `AGENT_SESSION_TIMEOUT_SECS` of idle (1800 in
compose; the idle path was not waited out and is unverified here). Posting to a
closed session id just starts a fresh one, no error. Within a session the model
answers from history; after `/close` the same question comes back "I'm not sure."
Independently of history, every turn is fire-and-forget saved to `memory`.

## Gotchas worth knowing

**Saved turns extract entities, and nothing else.** Driving conversation through
the stack created `Entity` nodes (`Fort Collins`, `banana`, a speaker's name) and
no profile data whatsoever — everything recallable came from
`remember_about_speaker`. `/context`, what `recall_about_speaker` reads, returns
only the speaker's attributes and preferences, so those entities are invisible to
recall. **If the model doesn't call the tool, the conversation is not
remembered.** That is the single most important thing on this page.

**And it often doesn't call it.** Measured: six identical turns of "Hi! My name is
Probefellow", fresh session each — three never called `set_speaker_name` at all
and answered "Nice to meet you, Probefellow!" having saved nothing. This is
unfixed. `deepseek-v4-flash` is not reliable at deciding to use a tool, and no
amount of prompt work has made it so.

**One provider, and the endpoint is a wire protocol, not a vendor.** The turn runs
on pydantic-ai (`llm/`), against a single OpenAI-compatible endpoint — compose
points `LLM_URL` at `https://api.deepseek.com` with model `deepseek-v4-flash`.
There is no `LLM_PROVIDER` switch any more.

**Thinking does not go through pydantic-ai's portable setting.**
`ModelSettings(thinking=...)` puts nothing on the wire for an OpenAI-compatible
endpoint — probed against the live API, `True`, `"high"` and `False` all produced
an identical request body. `model_settings` in `llm/agent.py` sends
`reasoning_effort` plus a `thinking` object in `extra_body` instead, which is what
DeepSeek reads. If that is ever "simplified" to the portable setting, reasoning
silently stops happening. See `.scratch/pydantic-ai-migration/probe.md`.

**Timezone** defaults to `America/Denver` (`AGENT_TIMEZONE`) — what the date line
and `get_current_time` report.
