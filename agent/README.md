# agent

The LLM turn-taker. `audio-pipeline` sends transcript segments over HTTP; the
agent returns text to speak and can call built-in tools, configured skills, MCP
servers, and an opt-in Harness notebook. Port 3003.

The matched framework pins are `pydantic-ai-harness[skills]==1.1.0` and
`pydantic-ai-slim[openai,mcp]==2.85.0`. Harness 1.1.0 requires exactly Pydantic
AI 2.85.0. `fastmcp-slim[server]==4.2.12` supports the real FastMCP integration
fixtures and configured stdio servers. Do not upgrade Pydantic AI independently
of Harness.

## Driving a turn without audio

```bash
curl -s localhost:3003/ -H 'Content-Type: application/json' -d '{
  "session_id":"probe","speaker_id":"<uuid>","speaker_label":"Piper",
  "transcript":{"text":"I work as a plumber."}}'
```

The JSON response has `text`, `thinking`, and `tool_calls`. Turns are saved to
Neo4j asynchronously. Use an obviously artificial speaker id and delete the
probe speaker after live testing.

Run local checks from `agent/`:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check .
```

## HTTP and streaming contract

`GET /health` returns `{"text":"ok"}`. `GET /profiles` and `GET /profiles/{id}`
return the existing summary and detail shapes. Detail includes the assembled
prompt and model settings; an unknown detail id returns 404.

`POST /` requires `session_id`, `speaker_id`, and `transcript`. Request headers:

- `X-Agent-Profile` selects a profile. An unknown id falls back to the default.
- `X-Thinking-Enabled` and `X-Reasoning-Effort` override model settings for one
  turn without replacing the cached profile agent. Enabled thinking without an
  effort defaults to `high`.
- `Accept: application/x-ndjson` selects streaming when the profile has
  `stream: true`.
- `X-Session-ID` and `X-Turn-ID` set trace ids for logs.

NDJSON contains zero or more `delta` events, any `tool_call` events, and exactly
one `final`. Deltas contain speakable text, never reasoning. `final.text` is the
stripped concatenation of emitted text, and turn finalization happens before
`final` is yielded. Text emitted before a tool call cannot be withdrawn and is
concatenated with post-tool text.

Without a configured model, both response modes retain the echo fallback.

## Profiles and built-in tools

Profiles live under `agents/`. `agents.yaml` selects `default_profile` and
stream/thinking defaults. Each profile directory has `agent.yaml` and `AGENT.md`.
A line such as `@TOOLS.md` includes a prompt file from the profile directory or
`agents/_shared/`.

Built-in tools are native Pydantic AI `Tool` objects in one module per tool under
`tools/`. `tools/__init__.py` is the explicit manifest; `TOOLS` controls
registration order and `TOOL_NAMES` is derived from it. Each tool module owns its
function signature, model-facing docstring, dispatch logic, result handling,
optional `prepare` hook, and any HTTP or filesystem implementation used only by
that tool. Implementations shared by multiple tools live inside the same package:
`tools/memory.py` serves the three speaker-memory tools and `tools/web.py` serves
the two web tools. Root modules retain non-tool concerns such as conversation
attribution and persistence in `memory.py`. Tool functions remain directly
callable from focused tests in `tests/tools/`.

To add a tool that uses existing services:

1. Create `tools/<tool_name>.py` with an async function and export
   `tool = Tool(<tool_name>, require_parameter_descriptions=True)`.
2. Add the module and its `tool` to the manifest in `tools/__init__.py`.
3. Add focused dispatch tests under `tests/tools/` for its observable behavior.

Add usage guidance to `agents/_shared/TOOLS.md` and opt explicit profiles in
through `allowed_tools`. Define a tool-specific external client in that tool's
module, then inject its instance through `ToolService` and construct it in
`api.py`.

`get_weather` uses the keyless [Open-Meteo](https://open-meteo.com/en/docs)
geocoding and forecast APIs. It returns current conditions and daily forecasts
in Fahrenheit and miles per hour. An omitted location defaults to Fort Collins,
CO; forecasts default to three days and are capped at Open-Meteo's 16-day limit.

`allowed_tools` filters only built-ins. Null or omitted allows every registered
built-in; an empty list allows none. `set_speaker_name` uses its own `prepare`
hook to withdraw itself for an already known speaker. Skills, MCP tools, and
Harness memory tools are controlled by their own settings and remain available
when `allowed_tools` is restrictive. `ToolReturn.metadata` remains application
bookkeeping and is not model-visible.

The API owns one cached agent per profile. Model and thinking overrides do not
create extra agents.

## Configuration-only skills

Put operator-owned Agent Skills in the existing configuration mount:

```text
agents/
  _skills/
    release-guide/
      SKILL.md
  example_profile/
    agent.yaml
    AGENT.md
```

Select exact names in `agent.yaml`:

```yaml
name: Example
description: Example profile
allowed_skills: [release-guide]
```

`SKILL.md` requires a description; `name` defaults to its directory name. The
model sees the selected catalog and calls `load_capability` with the skill id to
load its instructions. No Python edit is needed to add or select a skill.

An empty or omitted `allowed_skills` attaches no Skills capability and adds no
loader. Startup validates each selected catalog with the real Skills loader and
fails with the profile and skill name for unknown or invalid selections. Skills
are re-read on each run. `read_files` is disabled, skill scripts are not
executed, and the agent receives no shell or general filesystem capability.

## Configuration-only MCP servers

`agents/mcp.json` uses the standard `mcpServers` mapping. Server keys must match
`^[a-z][a-z0-9_]*$`. Stdio example:

```json
{
  "mcpServers": {
    "example_server": {
      "command": "${PYTHON_CMD:-python}",
      "args": ["/app/agents/example_mcp_server.py"],
      "env": {"MCP_API_KEY": "${MCP_API_KEY}"},
      "cwd": "/app/agents"
    }
  }
}
```

Streamable HTTP example:

```json
{
  "mcpServers": {
    "example_server": {
      "url": "https://${MCP_HOST}/mcp",
      "headers": {"Authorization": "Bearer ${MCP_API_KEY}"}
    }
  }
}
```

The real Pydantic AI loader supports `${VAR}` and `${VAR:-default}` expansion,
`command`/`args`/`env`/`cwd`, and `url`/`headers`. Keep credentials in environment
variables, never in committed JSON. Configuration errors and logs do not include
expanded header or environment values.

Select servers by key:

```yaml
allowed_mcps: [example_server]
```

Every tool is prefixed with its server key, so `get_time` becomes
`example_server_get_time`. Empty or omitted `allowed_mcps` attaches no MCP
servers. Repeated keys select the server once. A shared server has one toolset
and one lifecycle owner even when several profiles select it. Server
instructions are disabled.

Startup enters each selected server once, measures cold and warm discovery, and
logs both timings. No application schema cache is added. Restart the service to
load changed MCP JSON or profile selections. Unknown servers, malformed
configuration, discovery failures, and tool-prefix collisions fail startup with
the relevant profile or server name. Startup and shutdown close MCP resources in
reverse order before closing the model factory and shared HTTP client.

## Opt-in Harness SQLite memory

Harness memory is absent by default. Enable it only on an experimental profile:

```yaml
memory:
  backend: sqlite
  database: /data/agent-memory/harness.db
```

Only `sqlite` is supported. Unknown backends, unknown keys, and injection-related
keys fail profile loading; there is no setting that enables automatic injection.
The Compose `agent_memory` named volume persists `/data/agent-memory` across
container replacement.

Harness gives the model `write_memory`, `read_memory`, `search_memory`, and
`delete_memory`. Writes happen only when the model invokes the tool. Application
code derives the namespace from trusted turn data, never model arguments:

- identified speaker: `speaker/<speaker-id-path>`
- no speaker id: `session/<session-id-path>`

The profile ID supplies the final part of the scope. IDs that fit a single
Harness path segment retain their existing paths. Other IDs use a reversible
encoding that preserves whitespace and Unicode distinctions. Existing notes
previously written under a normalized ID stay at their original paths. Stores
are shared per resolved database path and own their SQLite operation lifecycles.

Writes carry application-only `profile_id`, `session_id`, optional `speaker_id`,
and `trusted` metadata. These fields are absent from tool schemas and prompts.
Harness memory tool arguments and results are redacted from tool-call logs.

`inject_memory=False` is fixed in code: no snapshot is automatically inserted
into a turn. This notebook is separate from Neo4j, with no implicit
synchronization in either direction. Existing Neo4j on-demand recall, explicit
remember, speaker attribution, trusted flags, asynchronous turn saves, and
background extraction remain the default memory path.

## DeepSeek and prompt behavior

`ModelFactory` still uses one OpenAI-compatible endpoint. Compose points it at
DeepSeek. Reasoning requests deliberately send both:

```python
OpenAIChatModelSettings(
    openai_reasoning_effort="high",
    extra_body={"thinking": {"type": "enabled"}},
)
```

Disabled reasoning sends `extra_body={"thinking": {"type": "disabled"}}`. The
portable Pydantic AI `thinking` setting previously put nothing on this wire and
must not replace these fields without a new live probe. Reasoning replay through
tool loops, streamed text/tool events, and tool metadata exclusion are covered by
the live probe procedure in `.scratch/pydantic-ai-migration/probe.md`.

Stored Neo4j or Harness memory is never assembled into the prompt automatically.
The model reaches Neo4j facts only through recall tools and Harness notes only
through its memory tools.

## Session history

Conversation history remains per `session_id`, in process memory only, and does
not survive restart. It expires after `AGENT_SESSION_TIMEOUT_SECS` of idle time
(1800 in Compose). Posting an expired id starts a fresh session. Harness SQLite
memory and Neo4j turns are independent of this short-term history expiration.
