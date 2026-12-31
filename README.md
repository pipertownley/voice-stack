# voice-stack

A real-time voice assistant. The audio pipeline performs voice activity detection, speech recognition, and speaker identification; the agent generates a response and calls tools; text-to-speech streams the reply to the browser. Neo4j stores long-term memory.

## Services

| Service | Port | Purpose |
| --- | --- | --- |
| `memory` | 3000 | Conversation history and speaker knowledge in Neo4j |
| `speaker-id` | 3001 | Voice embeddings, identification, and enrollment |
| `audio-pipeline` | 3002 | WebSocket audio, transcription, orchestration, and speech output |
| `agent` | 3003 | LLM profiles, prompts, skills, and tools |
| `web-ui` | 8080 | Browser client |

## Run the stack

Docker Compose runs the application, Neo4j, Whisper, and TTS. The bundled Whisper and TTS services require an NVIDIA GPU and the NVIDIA Container Toolkit.

Set `LLM_API_KEY` in `.env`. Set `HF_TOKEN` if your Hugging Face model downloads require authentication, then run:

```bash
docker compose up --build
```

Open http://localhost:8080. The Neo4j browser is available at http://localhost:7474.

## Development

Build and test the Rust workspace from the repository root:

```bash
cargo build --workspace
cargo test --workspace
```

The Python services have separate test suites in their respective directories. See `agent/README.md` for the agent API and operational details, and `audio-pipeline/README.md` for the WebSocket protocol and integration tests.

## Agent configuration

Agent configuration is mounted from `agent/agents/` into the agent container. Restart the agent after changing profiles, skills, or MCP configuration:

```bash
docker compose restart agent
```

### Create an agent

Create `agent/agents/<profile-id>/agent.yaml` and `agent/agents/<profile-id>/AGENT.md`. The directory name is the profile ID.

Example `agent.yaml`:

```yaml
name: Research
description: A concise web research assistant
voice: eryn
allowed_tools:
  - search_web
  - fetch_web_page
```

`name` and `description` are required. Optional settings include `model`, `temperature`, `max_tokens`, `thinking`, `reasoning_effort`, and `stream`. Setting `thinking: true` also requires `reasoning_effort`.

Omit `allowed_tools` to enable every built-in tool. Use an empty list to disable all built-in tools. Skills and MCP tools are enabled separately.

`AGENT.md` contains the system prompt:

```markdown
You are a research assistant. Answer briefly and cite the sources you used.
```

A prompt line such as `@TOOLS.md` includes a Markdown file from the same profile directory or `agent/agents/_shared/`.

Set the default profile in `agent/agents/agents.yaml`:

```yaml
default_profile: research
```

Clients can also select a profile with the `agent_id` WebSocket query parameter or the `X-Agent-Profile` HTTP header.

### Add a skill

Create `agent/agents/_skills/<skill-name>/SKILL.md` with a description and instructions:

```markdown
---
name: source-check
description: Verify claims against primary sources.
---

Prefer primary sources. Fetch each source before citing it, and distinguish
verified facts from unresolved claims.
```

Enable the skill by name in the profile's `agent.yaml`:

```yaml
allowed_skills:
  - source-check
```

The model can load selected skills through `load_capability`. Skills provide instructions; the agent does not execute skill scripts.

### Add an MCP server

Define servers in `agent/agents/mcp.json`. This example configures a streamable HTTP server:

```json
{
  "mcpServers": {
    "calendar": {
      "url": "https://${MCP_HOST}/mcp",
      "headers": {
        "Authorization": "Bearer ${MCP_API_KEY}"
      }
    }
  }
}
```

For a stdio server, use `command` instead of `url`, with optional `args`, `env`, and `cwd` fields. Environment references support `${VAR}` and `${VAR:-default}`. Make required variables available to the agent process and keep credentials out of committed files. Server keys must start with a lowercase letter and contain only lowercase letters, digits, and underscores.

Enable the server in each profile that should use it:

```yaml
allowed_mcps:
  - calendar
```

MCP tool names are prefixed with the server key. For example, the calendar server's `list_events` tool becomes `calendar_list_events`.

### Add a built-in tool

Built-in tools require Python changes:

1. Define an async function in `agent/tools.py`. Use `RunContext[RunDeps]` as the first parameter and type the remaining parameters.
2. Write the tool description and `Args:` entries in its docstring. Pydantic AI sends these to the model as the tool schema.
3. Access service dependencies through `ctx.deps.tools`. Add new dependencies to `ToolService` when necessary.
4. Add the function to `TOOLS` in `agent/tools.py`, then add its function name to `allowed_tools` for each profile that should use it.

Rebuild the agent after changing Python code:

```bash
docker compose up --build agent
```
