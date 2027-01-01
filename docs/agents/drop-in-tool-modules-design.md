# Drop-in agent tool modules

Status: Approved
Branch: `refactor/drop-in-tool-modules-design`

## Context

The eight built-in tools currently live in `agent/tools.py`. That file also owns
shared dependency types, argument vocabulary, service calls, result adaptation,
and the registry. A tool-specific availability rule for `set_speaker_name` lives
separately in `agent/llm/agent.py`.

The existing wiring tests identify two other consumers of tool names:
`allowed_tools` in profile YAML and `agents/_shared/TOOLS.md`. These serve
different purposes: registration makes a tool executable, profile configuration
grants access, and prompt guidance tells the model how to use it well.

The refactor should make the code seam obvious without hiding registration or
changing the model-facing tool contracts.

## Recommendation

Make `agent/tools/` a deep module with this small public interface:

```python
TOOLS: tuple[Tool[RunDeps], ...]
TOOL_NAMES: frozenset[str]
RunDeps: type
ToolService: type
```

Each built-in tool has its own module. A module exports one conventional `tool`
variable containing a native `pydantic_ai.Tool`. The package's `__init__.py` is
the explicit manifest and the only registration file.

Use Pydantic AI's existing `Tool` interface rather than adding a project-specific
base class, decorator, plugin protocol, or discovery framework. The pinned
version, 2.85.0, already supports function-derived names and schemas, required
parameter descriptions, and per-turn availability through `prepare`.

This puts dispatch, model documentation, argument definitions, result handling,
and availability for one tool in one place. Callers and tests continue to cross
the same `tools` package seam.

## Module interface

A normal tool looks like this:

```python
# agent/tools/get_current_time.py
from datetime import datetime

from pydantic_ai import RunContext, Tool

from config import AGENT_TZ

from .dependencies import RunDeps


async def get_current_time(ctx: RunContext[RunDeps]) -> str:
    """Get the current local date and time. Use when you need the precise
    time of day (the system prompt only carries the date)."""
    return datetime.now(AGENT_TZ).strftime("%A, %Y-%m-%d %H:%M %Z")


tool = Tool(
    get_current_time,
    require_parameter_descriptions=True,
)
```

The interface contract is:

- The public function name is the model-visible tool name. Keep names stable.
- The type annotations define the argument schema.
- The docstring and its `Args:` entries are model-facing wire format.
- The first argument is `RunContext[RunDeps]` when the tool needs turn state.
- The function returns model-facing text, or `ToolReturn` when application
  metadata must accompany the result.
- The module exports exactly one `tool`, constructed with native `Tool` options.
- `require_parameter_descriptions=True` makes incomplete model documentation
  fail during tool construction rather than waiting for a separate audit.

The function remains directly callable in focused dispatch tests. The `tool`
object is the registration artifact.

### Conditional availability

A tool owns its additional availability rule through the native `prepare` hook:

```python
# agent/tools/set_speaker_name.py
from pydantic_ai import RunContext, Tool, ToolDefinition


async def prepare_set_speaker_name(
    ctx: RunContext[RunDeps],
    tool_def: ToolDefinition,
) -> ToolDefinition | None:
    known_speaker = bool(
        ctx.deps.speaker_label and ctx.deps.speaker_label != "Unknown"
    )
    return None if known_speaker else tool_def


tool = Tool(
    set_speaker_name,
    prepare=prepare_set_speaker_name,
    require_parameter_descriptions=True,
)
```

Returning `None` withdraws only this tool for the current turn. The generic
profile filter in `llm/agent.py` no longer needs to know about speaker naming.

## Package layout

```text
agent/tools/
  __init__.py                 # Public manifest and dependency re-exports
  dependencies.py             # RunDeps and ToolService
  memory.py                   # Client shared by the three speaker-memory tools
  web.py                      # Client shared by the two web tools
  relations.py                # Relation vocabulary shared by two memory tools
  set_speaker_name.py
  recall_topic.py
  recall_about_speaker.py
  remember_about_speaker.py
  get_current_time.py
  get_weather.py
  fetch_web_page.py
  search_web.py
  manage_notes.py
```

`relations.py` is limited to the existing `Relation` literal. `NoteAction`
belongs only in `manage_notes.py`. Other sharing should wait until two tool
modules actually need it.

The manifest is deliberately explicit:

```python
# agent/tools/__init__.py
from . import (
    fetch_web_page,
    get_current_time,
    get_weather,
    manage_notes,
    recall_about_speaker,
    recall_topic,
    remember_about_speaker,
    search_web,
    set_speaker_name,
)
from .dependencies import RunDeps, ToolService

TOOLS = (
    set_speaker_name.tool,
    recall_topic.tool,
    recall_about_speaker.tool,
    remember_about_speaker.tool,
    get_current_time.tool,
    get_weather.tool,
    fetch_web_page.tool,
    search_web.tool,
    manage_notes.tool,
)
TOOL_NAMES = frozenset(tool.name for tool in TOOLS)

if len(TOOL_NAMES) != len(TOOLS):
    raise ValueError("duplicate built-in tool name")
```

Keep the current order so generated definitions and tests remain deterministic.
Re-exporting `RunDeps` and `ToolService` preserves every existing
`from tools import ...` caller during the mechanical move.

## Adding a tool

For a tool that uses existing services:

1. Create `agent/tools/<tool_name>.py` with the function and exported `tool`.
2. Add the module to the two small manifest lists in `agent/tools/__init__.py`.
3. Add focused dispatch tests for behavior beyond simple pass-through logic.

The generic registry, schema, profile-validation, collision, and documentation
tests require no tool-specific edits.

Two intentional product decisions remain separate from code registration:

- Add the name to a profile's `allowed_tools` only when that profile should have
  access. `None` continues to allow every registered built-in; an explicit list
  continues to deny unlisted tools by default.
- Add prompt guidance to `TOOLS.md` when the model needs usage policy beyond the
  function docstring. The existing documentation wiring test currently makes
  this mandatory for every built-in and should continue to do so.

A tool-specific external or filesystem client lives in that tool's module. Its
instance is injected through `ToolService` and constructed in the `api.py`
composition root. When multiple tools share one implementation, that
implementation lives in an internal module under `tools/`, as `memory.py` and
`web.py` do.

## Ownership after the refactor

### Tool modules

Each tool module owns:

- Its model-visible name, description, and argument schema.
- Translation between model arguments and service-method arguments.
- Speaker or session context needed by the call.
- Tool-specific empty-result and no-speaker behavior.
- Conversion of `ToolResult` to `ToolReturn` when metadata is required.
- Optional per-turn schema preparation or availability.

### `tools/__init__.py`

The package owns registration order, the built-in name set, duplicate-name
validation, and the stable imports used by the rest of the agent. Filesystem
scanning and import-time self-registration are unnecessary for this small
built-in set and would make the active set harder to review.

### `tools/dependencies.py`

This module owns `RunDeps` and `ToolService`. Tool-implementation imports used
only for type annotations are guarded by `TYPE_CHECKING`, so tool modules can
import `RunDeps` without creating runtime import cycles.

### `llm/agent.py`

`create_agent` passes `TOOLS` directly to Pydantic AI. `_prepare_tools` retains
only generic profile authorization:

- Non-built-in tools pass through.
- Built-ins pass when `allowed_tools` is `None` or contains the name.
- Tool-specific `prepare` hooks handle their own availability.

### `llm/registry.py`

The existing MCP, skills, and Harness memory collision checks continue to consume
`TOOL_NAMES`. They need no knowledge of individual built-in modules.

### Implementation ownership and `tool_results.py`

A tool module contains every implementation used only by that tool, including
its external client and response formatting. Implementations shared by several
tools live inside `tools/`; sharing does not justify moving them into the agent
root. Root `memory.py` retains conversation attribution and persistence because
the API uses them outside tool calls. Its model-invoked recall, context, and
remember operations live in `tools/memory.py` as `MemoryToolService`.

`ToolResult`, `tool_error`, and `is_tool_error` keep their current shared result
responsibilities.

## Test design

The package interface is the main test surface, with focused tests at individual
tool interfaces where dispatch logic exists.

### Generic wiring tests

Keep `test_tool_wiring.py` as the registry-level suite:

- Every registered built-in reaches the model when access is unrestricted.
- `allowed_tools` narrows built-ins without filtering MCP or capability tools.
- Every exposed tool has a description and parameter descriptions.
- Every profile `allowed_tools` entry names a registered built-in.
- Prompt documentation names only real tools and relation values.
- Duplicate built-in names fail package import.
- `TOOL_NAMES` exactly matches the names in `TOOLS`.

These tests iterate over the manifest; adding a tool does not require editing
them.

### Focused tool tests

Split `test_tools.py` by tool under `agent/tests/tools/`. Preserve tests for
observable behavior, especially:

- Speaker ID propagation and absent-speaker handling.
- `None` to empty-string translation for memory and notes service calls.
- Empty speaker-context fallback text.
- `ToolResult.text`/`meta` separation into `ToolReturn`.
- Known and unknown speaker availability for `set_speaker_name`.

Mocks remain appropriate for dispatch and argument shaping. Existing service
contract tests remain the evidence for real dependency behavior.

### Contract equivalence

Before moving the functions, capture each built-in's name, description, and
parameter JSON schema through `offered_tools`. After the move, assert equality
with that baseline for both an unknown speaker and a known speaker. Also run one
representative call through Pydantic AI for a plain-string result and for
`set_speaker_name` metadata.

The expected result is identical model-facing schemas and results, with code
organization as the only change.

## Migration sequence

1. **Pin the contract.** Add schema and availability characterization coverage
   through the current agent interface.
2. **Create the package.** Move `RunDeps`, `ToolService`, `Relation`, and all
   eight functions unchanged into the layout above. Replace the function list
   with native `Tool` objects and preserve package-level imports.
3. **Localize availability.** Move the known-speaker rule from
   `llm/agent.py` into `set_speaker_name.py`; leave generic profile filtering in
   place.
4. **Localize tests.** Split tool-specific dispatch tests while keeping generic
   wiring tests manifest-driven.
5. **Update developer documentation.** Replace the fixed built-in inventory in
   `agent/README.md` with the manifest location, module contract, and three-step
   registration procedure. Keep the profile semantics documented there.
6. **Co-locate implementations.** Move tool-specific clients beside their tools,
   place implementations shared by tools inside `tools/`, and split
   model-invoked memory operations from API-owned conversation persistence.

Each step should run:

```bash
cd agent
.venv/bin/python -m pip check
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check .
```

## Acceptance criteria

- A built-in using existing dependencies is registered by adding one module and
  listing it in `tools/__init__.py`.
- Adding an ordinary built-in requires no edit to `llm/agent.py`,
  `llm/registry.py`, `llm/runner.py`, or `api.py`.
- Tool-specific availability and external or filesystem implementations live in
  the tool's module; shared tool implementations live inside `tools/`.
- Existing imports of `TOOLS`, `TOOL_NAMES`, `RunDeps`, and `ToolService` keep
  working.
- Tool names, descriptions, parameter schemas, ordering, results, metadata, and
  profile filtering match the pre-refactor contract.
- All generic wiring tests derive their expectations from the manifest.
- The standard agent checks and the contract-equivalence tests pass.
