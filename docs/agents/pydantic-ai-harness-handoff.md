# Pydantic AI Harness migration: implementation handoff

## Mission

Create and implement `experiment/pydantic-ai-harness`. Add Pydantic AI Harness to the existing Python agent so operators can add skills and MCP servers through configuration, and experiment with an opt-in Harness memory backend. Preserve the current voice API, DeepSeek behavior, built-in tools, speaker policy, and Neo4j memory path.

The branch is complete when:

1. A profile can select a `SKILL.md` skill with `allowed_skills` and use it without Python changes.
2. A profile can select a named MCP server with `allowed_mcps`, call its prefixed tool, and stream the result without Python changes.
3. An opt-in profile can use SQLite Harness memory with `inject_memory=False`; existing profiles keep Neo4j-only behavior.
4. Existing and new tests pass, real dependency probes succeed, and the live HTTP/NDJSON and voice paths are checked.
5. Configuration and operational behavior are documented in `agent/README.md`.

Durable conversation sessions, Step Persistence, durable execution engines, and additional memory backends are follow-up work after this branch is reviewed.

## Read first

- `docs/agents/agent-harness-research.md`: framework comparison and official source links.
- `CLAUDE.md`: integration-test rules, real-dependency probing, mutation checking, and Neo4j ownership.
- `agent/README.md`: current service behavior and operator documentation.
- `agent/llm/agent.py`: `ModelFactory`, `model_settings`, `_prepare_tools`, and `create_agent`.
- `agent/llm/runner.py`: non-streaming/streaming tool-call and thinking behavior.
- `agent/api.py`: profile resolution, shared agent, request lifecycle, and finalization.
- `agent/config.py`: profile schema and the current unimplemented skills/MCP warnings.
- `agent/sessions.py`: process-local history and idle expiration.
- `agent/tests/conftest.py`, `agent/tests/test_tool_wiring.py`, `agent/tests/test_api.py`, and `agent/tests/test_runner.py`: current test seams.
- `.scratch/pydantic-ai-migration/probe.md`: observed DeepSeek wire behavior from pydantic-ai 2.41.0.
- Official references: [Harness](https://ai.pydantic.dev/harness/), [Skills](https://ai.pydantic.dev/harness/skills/), [MCP client](https://ai.pydantic.dev/mcp/client/), [Memory](https://ai.pydantic.dev/harness/memory/).

## Baseline and workspace state

- Current branch at handoff: `main` tracking `origin/main`.
- Intentional existing untracked file: `docs/agents/agent-harness-research.md`. Preserve it. The new handoff plan is also documentation, not implementation.
- `agent/requirements.txt` currently allows `pydantic-ai-slim[openai]>=2.41`; the baseline virtual environment has 2.41.0.
- Baseline verified on 2026-12-28 from `agent/`: `.venv/bin/python -m pytest tests/ -q` produced **116 passed, 2 warnings**.
- `agent/Dockerfile` uses Python 3.11, satisfying Harness's Python 3.11+ requirement.
- Compose already mounts `./agent/agents` at `/app/agents`, so skills and MCP configuration under that directory need no new configuration mount.

Create the branch from current `main` without discarding existing files:

```bash
git switch -c experiment/pydantic-ai-harness
```

If the branch already exists, inspect it and switch to it instead. Do not reset or clean the workspace.

## Behavior that must remain true

1. `POST /`, profile selection and thinking headers, `/profiles`, `/health`, JSON responses, and NDJSON responses retain their current shapes.
2. NDJSON continues to emit `delta`, `tool_call`, and exactly one `final`. Spoken deltas contain text, never reasoning. `final.text` remains the stripped concatenation of emitted text.
3. The eight existing tools and `RunDeps` behavior remain available. `set_speaker_name` is still withdrawn for known speakers, and `ToolReturn.metadata` remains application-only bookkeeping.
4. DeepSeek reasoning requests retain `openai_reasoning_effort` and `extra_body={"thinking": ...}`. Reasoning must survive a tool loop. Do not replace this with the portable `thinking` setting without a new live wire probe proving equivalence.
5. `allowed_tools` continues to filter the eight built-in tools. Skills, Harness memory tools, and prefixed MCP tools are governed independently by `allowed_skills`, the optional memory config, and `allowed_mcps`.
6. Neo4j remains the default long-term memory system. Recall stays on demand. Existing asynchronous turn saves, background extraction, explicit remember, speaker attribution, and trusted flags keep their current behavior.
7. Harness memory never automatically injects a snapshot. It is an opt-in, separate notebook with no implicit synchronization to or from Neo4j.
8. Do not add `Coder`, `Shell`, or general filesystem capabilities to the voice agent. Application-owned `Skills` needs only its own `LocalWorkspaceBackend`.
9. Do not log MCP headers, environment expansions, credentials, memory contents, or secrets.

## Implementation plan

### Phase 1: Upgrade and pin the matched framework pair

1. Select a current stable Harness 1.N release and its exact matched Pydantic AI release. Harness 1.0.0 pairs with Pydantic AI 2.84.0; later 1.N releases pair with 2.(84+N), including matching patch versions.
2. In `agent/requirements.txt`, replace the standalone slim dependency with an exactly pinned `pydantic-ai-harness` requirement including the `skills`, OpenAI, and MCP extras supported by the selected release. Let Harness enforce the matching `pydantic-ai-slim` version. If the MCP extra must be declared on slim in the selected release, keep both requirements on the exact matched version.
3. Install into `agent/.venv`, run `pip check`, and record both actual package versions. Do not independently advance slim past Harness's pin.
4. Run the full agent suite. Fix upgrade compatibility before adding capabilities.
5. Repeat the live DeepSeek probes in `.scratch/pydantic-ai-migration/probe.md`: enabled/disabled request bodies, reasoning replay after a tool call, tool metadata exclusion, and streamed text/tool events. Update the probe document with the new versions and observed results.

**Gate:** Stop and resolve any reasoning, history, tool-schema, or streaming regression before Phase 2.

### Phase 2: Introduce a profile-aware agent registry

Add `agent/llm/registry.py` with an `AgentRegistry` that owns one cached agent per profile plus shared MCP toolsets and their lifecycle.

1. Extend `create_agent` with optional capabilities, toolsets, and an explicit stable agent name. Keep `create_agent()` with no arguments compatible with existing unit fixtures.
2. Build agents from the loaded `ProfileRepository` during FastAPI lifespan. Store the registry on `app.state`; resolve each request's agent using the already-resolved `profile.id`. Thinking-header overrides affect model settings only and do not require another agent.
3. Keep `PrepareTools(_prepare_tools)` on every agent. Change `_prepare_tools` to partition built-in tools using `TOOL_NAMES`: apply `allowed_tools` and known-speaker filtering only to that partition, then return the remaining Harness/MCP tools alongside the filtered built-ins.
4. Use `AsyncExitStack` or an equivalent owner in lifespan/registry startup and shutdown. Enter each unique MCP toolset once, and close resources in reverse order before the model factory and shared HTTP client close.
5. Fail startup with a clear profile/server/skill name for unknown configured skills or MCP server keys, malformed registry configuration, and tool-prefix collisions. Remove the two “runtime not implemented” warnings from `ProfileRepository.load`.
6. Measure cold and warm MCP discovery. Add schema caching only if measured latency warrants it; document invalidation and server-change behavior if added.

### Phase 3: Activate config-only skills

Use the existing configuration root:

```text
agent/agents/
  _skills/
    <skill-name>/
      SKILL.md
  mcp.json
```

1. For a profile with skills, construct `Skills("_skills", include=profile.allowed_skills, unknown_names="error", workspace=LocalWorkspaceBackend(<resolved AGENTS_CONFIG_PATH>))`.
2. Treat `allowed_skills: []` as no skills and omit the capability so no skill-loading tool appears unnecessarily. Preserve explicit selection; do not change an empty list to mean all skills.
3. Validate each profile's selected catalog during registry startup using the real Skills loader. Skills are application/operator-owned files. Keep `read_files=False` initially and do not add script execution.
4. Prove the generic path with a temporary scratch profile and skill: create only `agent.yaml`, `AGENT.md`, and `_skills/<name>/SKILL.md`, then observe the model call `load_capability` and follow the skill. No registry code change is allowed for this proof.
5. Test inclusion, profile isolation, empty selection, unknown-name startup failure, and coexistence with a restrictive `allowed_tools` list.

### Phase 4: Activate config-only MCP servers

Use `agent/agents/mcp.json` with the standard shape:

```json
{
  "mcpServers": {
    "example_server": {
      "url": "http://example:8000/mcp"
    }
  }
}
```

Support stdio (`command`, `args`, `env`, `cwd`) and HTTP (`url`, `headers`) using the selected Pydantic AI release's real loader/transport behavior, including `${VAR}` expansion. Keep a name-to-toolset registry; do not rely on JSON order when selecting profile servers.

1. Require server keys matching `^[a-z][a-z0-9_]*$`. Prefix every selected toolset with its server key using `.prefixed(server_key)`, producing names such as `example_server_get_time`.
2. Select only `profile.allowed_mcps`. An empty list attaches no MCP toolsets. Share a toolset instance between profiles that select the same server, with one lifecycle owner.
3. Leave MCP server instructions disabled initially. Preserve framework tool-error behavior unless a live probe identifies a voice-specific need to change it.
4. Add an empty default `mcp.json` and document stdio/HTTP examples with environment-variable placeholders, never real credentials.
5. Add integration coverage using a real in-process FastMCP server, not a mock of MCP. Verify discovery, prefixing, actual invocation, profile isolation, and NDJSON `tool_call`/`final` events. Also run one real stdio server through `mcp.json` to cover subprocess startup and shutdown.
6. Prove the config-only path by adding a scratch MCP entry and enabling its key on a scratch profile without changing Python. Record discovery latency and the exact called tool name.

### Phase 5: Add an opt-in SQLite Harness memory experiment

Add an optional profile mapping; absence means current behavior:

```yaml
memory:
  backend: sqlite
  database: /data/agent-memory/harness.db
```

Only `sqlite` is supported in this branch. Reject unknown backends and injection-related config keys. Construct `Memory(SqliteMemoryStore(...), inject_memory=False, ...)`; do not expose a configuration switch that enables automatic injection.

1. Add `session_id` and `trusted` to `RunDeps` and populate them from `SegmentPayload`.
2. Namespace memory from application data, never model arguments: `speaker:<speaker_id>` when identified, otherwise `session:<session_id>`. Normalize and validate the namespace. Use the profile id as the Harness `agent_name`.
3. Attach write metadata containing `profile_id`, `session_id`, `speaker_id` when present, and `trusted`. Keep this metadata out of the model schema and prompt.
4. Share a store per resolved database path and give it an explicit lifespan if required by the installed release. Add a Compose named volume for `/data/agent-memory` so the opt-in experiment survives container replacement.
5. Expose only the enabled backend in profile detail output if useful; do not expose connection details.
6. Keep all current `MemoryService` calls and Neo4j extraction untouched. Harness notebook writes are model-invoked operations only.
7. Test with real SQLite: write/read/search, persistence across store instances, two-speaker isolation, session fallback, metadata, no automatic prompt injection, and no additional Neo4j calls. Existing `test_turn_never_injects_speaker_memory` must remain and pass.

### Phase 6: Documentation and focused regression tests

1. Update `agent/README.md`: matched version pins, `_skills` layout, `mcp.json`, profile examples, tool-prefix behavior, lifecycle/failure behavior, SQLite memory semantics, and the fact that session history remains process-local.
2. Update affected `agent/agents/_shared/TOOLS.md` guidance only if the model needs guidance to distinguish on-demand Harness memory from Neo4j recall. Keep `test_prompt_names_only_real_tools` accurate.
3. Update `agent/tests/conftest.py` fixtures for the registry while preserving the no-argument `create_agent` fixture for focused agent tests.
4. Add focused tests to existing test modules or new `test_registry.py`, `test_skills.py`, `test_mcp.py`, and `test_harness_memory.py` modules.
5. Cover per-profile agent reuse, correct profile selection, thinking overrides, built-in tool filtering with Harness tools present, startup cleanup, MCP failures, non-streaming and streaming calls, and the existing echo fallback.
6. Follow `CLAUDE.md`: probe real dependencies before encoding their behavior in tests, and mutation-check each new test by breaking the relevant behavior, watching the test fail, then restoring the code.

## Verification sequence

Run from the repository root unless noted:

```bash
cd agent
.venv/bin/python -m pip check
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check .
cd ..
docker compose build agent
docker compose up -d agent
curl -fsS http://localhost:3003/health
```

Then perform these real checks and record evidence:

1. **Existing API:** Drive a normal JSON turn and an NDJSON turn with the default profile. Compare event names and response fields with current behavior.
2. **DeepSeek:** Capture request bodies for reasoning off/on and a multi-step tool call. Confirm reasoning is replayed and tool metadata is absent from model-visible tool messages.
3. **Skill:** Run the scratch config-only skill and capture the actual `load_capability` call and resulting behavior.
4. **MCP:** Run the scratch config-only stdio server and capture an actual prefixed tool invocation and its streamed `tool_call` event. Confirm the subprocess exits on service shutdown.
5. **Memory:** With Harness memory disabled, drive a fact-dense turn through the live stack and inspect Neo4j after the extraction sweep as required by `CLAUDE.md`. Use obviously artificial test text and clean up the test speaker. With SQLite memory enabled on the scratch profile, inspect the actual database after a model-invoked write and verify no snapshot was injected.
6. **Voice path:** Run `scripts/e2e_stream_test.py` with a suitable 16 kHz mono WAV and inspect agent/audio-pipeline logs for the expected tool and response sequence. Exercise the real streamed voice/TTS path and report exactly what was observed; the WAV script alone only establishes the WebSocket/transcript path.
7. **Workspace:** Run `git diff --check` and `git status --short`. Remove generated databases, logs, temporary profiles, scratch MCP configuration, and probe artifacts that are not intended deliverables. Keep intentional documentation and test fixtures.

## Acceptance criteria

- All pre-existing tests plus new tests pass; lint, `pip check`, image build, and service health pass.
- Current production profiles behave the same with empty `allowed_skills`, empty `allowed_mcps`, and no Harness memory config.
- One skill and one MCP server are each added through configuration and called successfully without Python edits.
- A restrictive built-in `allowed_tools` list does not hide enabled skills, memory tools, or MCP tools; known-speaker behavior still applies to `set_speaker_name`.
- No reasoning appears in spoken deltas, no tool metadata reaches the model wire, and streamed finalization still records turns before `final`.
- Neo4j writes and extraction are observed on the default path. SQLite memory is isolated by namespace, durable across store recreation, and never auto-injected.
- MCP connections/subprocesses close cleanly, failures identify the configured server, and no credentials appear in logs or committed files.
- The final handoff lists commands run, live evidence, package versions, any unverified checks, and any unrelated pre-existing failures.

## Follow-up after branch review

1. Extract a `SessionStore` from `SessionService`, preserving in-memory idle expiration as the default, then add durable SQLite history with explicit restart and expiry semantics.
2. Evaluate Harness Step Persistence for run resume/fork separately from conversation-history persistence.
3. Add PostgreSQL, Pixeltable, or custom memory backends behind the same opt-in profile interface after comparing recall quality, provenance, latency, and operational cost.
4. Consider durable execution only after interruption, idempotency, and side-effect recovery requirements are written down.

## Copy-paste kickoff for the new session

> Read `docs/agents/pydantic-ai-harness-handoff.md` and execute it as the implementation plan. Work on `experiment/pydantic-ai-harness`. Preserve the API/NDJSON, DeepSeek, speaker, and Neo4j invariants. Probe real dependencies before writing tests that encode their behavior, mutation-check new tests, and complete the live validation evidence before calling the branch done. The existing research and handoff documents are intentional workspace files; do not discard them.
