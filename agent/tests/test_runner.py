"""The turn loop: what run_turn and stream_turn hand back to api.py.

These drive the real pydantic-ai agent against a scripted model, so the tool
loop, the event stream and the message plumbing are the production ones. What
the real DeepSeek endpoint does — the thinking payload, reasoning replay,
metadata staying off the wire — is pinned in .scratch/pydantic-ai-migration/probe.md
and cannot be discovered here.
"""

from unittest.mock import MagicMock

from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingPart,
    DeltaToolCall,
    FunctionModel,
)
from pydantic_ai.settings import ModelSettings

from llm import run_turn, stream_turn
from llm.runner import ERROR_TEXT
from tool_results import ToolResult

SETTINGS = ModelSettings()


def replies(*scripted):
    """A model that returns each scripted ModelResponse in turn."""
    calls = iter(scripted)

    async def fn(messages, info: AgentInfo) -> ModelResponse:
        return next(calls)

    return FunctionModel(fn)


async def collect(gen) -> list[dict]:
    return [event async for event in gen]


async def test_run_turn_returns_stripped_text(agent, run_deps):
    text, thinking, tool_calls = await run_turn(
        agent,
        "[User]: hi",
        run_deps,
        [],
        replies(ModelResponse(parts=[TextPart("  hello  ")])),
        SETTINGS,
    )

    assert (text, thinking, tool_calls) == ("hello", None, None)


async def test_run_turn_surfaces_thinking(agent, run_deps):
    _, thinking, _ = await run_turn(
        agent,
        "[User]: hi",
        run_deps,
        [],
        replies(ModelResponse(parts=[ThinkingPart("weighing it"), TextPart("hello")])),
        SETTINGS,
    )

    assert thinking == "weighing it"


async def test_run_turn_executes_a_tool_and_logs_the_call(agent, run_deps, mock_http_client):
    mock_http_client.get.return_value = MagicMock(
        json=MagicMock(return_value={"context": "works_as: plumber"})
    )

    text, _, tool_calls = await run_turn(
        agent,
        "[User]: what do I do",
        run_deps,
        [],
        replies(
            ModelResponse(
                parts=[ToolCallPart("recall_about_speaker", {"relation": "works_as"}, tool_call_id="t1")]
            ),
            ModelResponse(parts=[TextPart("You are a plumber.")]),
        ),
        SETTINGS,
    )

    assert text == "You are a plumber."
    assert len(tool_calls) == 1
    assert tool_calls[0]["name"] == "recall_about_speaker"
    assert tool_calls[0]["result"] == "works_as: plumber"


async def test_run_turn_carries_tool_metadata_without_showing_it_to_the_model(agent, run_deps):
    """The canonical id after a speaker merge is bookkeeping for api.py. It has
    to reach the tool_calls log and must never reach the model."""
    async def set_name(name, speaker_id=None):
        return ToolResult(
            text="speaker named: Quillsworth", meta={"merged": True, "canonical_id": "canon-1"}
        )

    run_deps.tools.pipeline.set_speaker_name = set_name
    run_deps.speaker_label = "Unknown"

    seen = []

    async def fn(messages, info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if len(seen) == 1:
            return ModelResponse(
                parts=[ToolCallPart("set_speaker_name", {"name": "Quillsworth"}, tool_call_id="t1")]
            )
        return ModelResponse(parts=[TextPart("Hello Quillsworth.")])

    _, _, tool_calls = await run_turn(
        agent, "[Unknown]: I'm Quillsworth", run_deps, [], FunctionModel(fn), SETTINGS
    )

    assert tool_calls[0]["meta"] == {"merged": True, "canonical_id": "canon-1"}
    tool_return = seen[1][-1].parts[0]
    assert tool_return.content == "speaker named: Quillsworth"
    assert "canon-1" not in str(tool_return.content)


async def test_run_turn_falls_back_when_the_model_raises(agent, run_deps):
    async def boom(messages, info: AgentInfo) -> ModelResponse:
        raise RuntimeError("upstream on fire")

    assert await run_turn(agent, "[User]: hi", run_deps, [], FunctionModel(boom), SETTINGS) == (
        ERROR_TEXT,
        None,
        None,
    )


async def test_run_turn_stops_a_runaway_tool_loop(agent, run_deps):
    """A model that only ever calls tools must not loop forever. The cap trips
    the usage limit, which lands in the error fallback rather than an empty reply."""
    async def always_tool(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("get_current_time", {}, tool_call_id="t")])

    text, _, _ = await run_turn(agent, "[User]: hi", run_deps, [], FunctionModel(always_tool), SETTINGS)

    assert text == ERROR_TEXT


async def test_stream_turn_emits_deltas_then_one_final(agent, run_deps):
    async def stream(messages, info: AgentInfo):
        yield "Hel"
        yield "lo."

    events = await collect(
        stream_turn(agent, "[User]: hi", run_deps, [], FunctionModel(stream_function=stream), SETTINGS)
    )

    assert [e["type"] for e in events] == ["delta", "delta", "final"]
    assert events[-1]["text"] == "Hello."


async def test_stream_turn_final_text_equals_the_concatenated_deltas(agent, run_deps):
    """Spoken text comes from the deltas and recorded text from the final. If
    they diverge, the agent says one thing and remembers another."""
    async def stream(messages, info: AgentInfo):
        for chunk in ("The ", "flange ", "is ", "zorbulated."):
            yield chunk

    events = await collect(
        stream_turn(agent, "[User]: hi", run_deps, [], FunctionModel(stream_function=stream), SETTINGS)
    )

    deltas = "".join(e["text"] for e in events if e["type"] == "delta")
    assert deltas.strip() == events[-1]["text"]


async def test_stream_turn_never_speaks_thinking(agent, run_deps):
    async def stream(messages, info: AgentInfo):
        yield {0: DeltaThinkingPart(content="secret deliberation")}
        yield "Hello."

    events = await collect(
        stream_turn(agent, "[User]: hi", run_deps, [], FunctionModel(stream_function=stream), SETTINGS)
    )

    spoken = "".join(e["text"] for e in events if e["type"] == "delta")
    assert "secret deliberation" not in spoken
    assert events[-1]["thinking"] == "secret deliberation"


async def test_stream_turn_never_speaks_continued_thinking(agent, run_deps):
    """Thinking arrives as a stream of deltas, not one part — that is what the
    live endpoint does. The first chunk and every chunk after it take different
    code paths, so both are pinned."""
    async def stream(messages, info: AgentInfo):
        yield {0: DeltaThinkingPart(content="secret ")}
        yield {0: DeltaThinkingPart(content="deliberation")}
        yield "Hello."

    events = await collect(
        stream_turn(agent, "[User]: hi", run_deps, [], FunctionModel(stream_function=stream), SETTINGS)
    )

    spoken = "".join(e["text"] for e in events if e["type"] == "delta")
    assert spoken == "Hello."
    assert events[-1]["thinking"] == "secret deliberation"


async def test_stream_turn_yields_a_tool_call_event(agent, run_deps, mock_http_client):
    mock_http_client.get.return_value = MagicMock(
        json=MagicMock(return_value={"context": "works_as: plumber"})
    )

    calls = 0

    async def stream(messages, info: AgentInfo):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                0: DeltaToolCall(
                    name="recall_about_speaker",
                    json_args='{"relation": "works_as"}',
                    tool_call_id="t1",
                )
            }
        else:
            yield "You are a plumber."

    events = await collect(
        stream_turn(agent, "[User]: hi", run_deps, [], FunctionModel(stream_function=stream), SETTINGS)
    )

    tool_events = [e for e in events if e["type"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["name"] == "recall_about_speaker"
    assert tool_events[0]["result"] == "works_as: plumber"
    assert events[-1]["tool_calls"][0]["name"] == "recall_about_speaker"


async def test_stream_turn_always_ends_in_a_final_even_when_the_model_raises(agent, run_deps):
    async def boom(messages, info: AgentInfo):
        raise RuntimeError("upstream on fire")
        yield ""

    events = await collect(
        stream_turn(agent, "[User]: hi", run_deps, [], FunctionModel(stream_function=boom), SETTINGS)
    )

    assert [e["type"] for e in events] == ["delta", "final"]
    assert events[-1]["text"] == ERROR_TEXT


def test_harness_memory_tool_logs_redact_content(capsys):
    from llm.runner import _log_tool_call

    _log_tool_call("write_memory", '{"content":"quorvex-private-661"}', "quorvex-private-661")
    output = capsys.readouterr().out

    assert "write_memory" in output
    assert "quorvex-private-661" not in output
