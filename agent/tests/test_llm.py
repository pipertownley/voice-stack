"""Tests for LLM providers."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from config import AgentProfile
from llm import OllamaProvider, OpenAIProvider
from llm.base import CompletionResult, LLMService, TextDelta, ToolCallInfo
from memory import MemoryService
from models import SegmentPayload
from pipeline import PipelineService
from tools import ToolService


@pytest.fixture
def payload() -> SegmentPayload:
    return SegmentPayload(
        session_id="s1",
        transcript={"text": "hello"},
        speaker_id="spk1",
        speaker_label="User",
    )


def make_message(**kwargs) -> MagicMock:
    msg = MagicMock()
    msg.content = kwargs.get("content", "")
    msg.reasoning_content = kwargs.get("reasoning_content")
    msg.reasoning = kwargs.get("reasoning")
    msg.thinking = kwargs.get("thinking")
    msg.tool_calls = kwargs.get("tool_calls")
    return msg


def make_response(message: MagicMock) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock(message=message)]
    return resp


def make_ollama_message(**kwargs) -> MagicMock:
    msg = MagicMock()
    msg.content = kwargs.get("content", "")
    msg.thinking = kwargs.get("thinking")
    msg.tool_calls = kwargs.get("tool_calls")
    return msg


def make_ollama_response(message: MagicMock) -> MagicMock:
    resp = MagicMock()
    resp.message = message
    return resp


def thinking_profile(sample_profile: AgentProfile) -> AgentProfile:
    profile = AgentProfile(
        id=sample_profile.id,
        name=sample_profile.name,
        description=sample_profile.description,
        prompt=sample_profile.prompt,
        is_default=sample_profile.is_default,
        voice=sample_profile.voice,
        model=sample_profile.model,
        temperature=sample_profile.temperature,
        max_tokens=sample_profile.max_tokens,
        thinking=True,
        reasoning_effort="high",
        allowed_tools=sample_profile.allowed_tools,
        allowed_skills=sample_profile.allowed_skills,
        allowed_mcps=sample_profile.allowed_mcps,
    )
    return profile


def test_build_messages_system_only(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_messages(payload, sample_profile, history=[])

    assert messages[0]["role"] == "system"
    assert sample_profile.prompt in messages[0]["content"]
    assert messages[-1]["role"] == "user"
    assert "[User]: hello" in messages[-1]["content"]


def test_build_messages_includes_history(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    history = [
        {"role": "user", "text": " earlier", "speaker": "User", "timestamp": "2026-07-12 06:15"},
        {"role": "agent", "text": " reply", "reasoning": "because", "timestamp": "2026-07-12 06:15"},
    ]
    messages = provider.build_messages(payload, sample_profile, history=history)

    user_msg = next(m for m in messages if m["role"] == "user" and "earlier" in m["content"])
    assert "[2026-07-12 06:15]" in user_msg["content"]
    # The model's own past replies are shown WITHOUT timestamps — a
    # timestamped assistant turn is a template it will imitate out loud.
    assistant_msg = next(m for m in messages if m["role"] == "assistant")
    assert "[2026-07-12 06:15]" not in assistant_msg["content"]
    assert assistant_msg["content"] == " reply"
    assert any(m.get("role") == "assistant" and m.get("reasoning_content") == "because" for m in messages)


def test_build_messages_puts_date_at_top_of_system_prompt(
    payload: SegmentPayload, sample_profile: AgentProfile
):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_messages(
        payload, sample_profile, history=[], today="Sunday, 2026-07-12"
    )

    # Only the date rides the system prompt, at the top; the user message it
    # replies to carries no timestamp for it to mirror. Precise time is a tool.
    assert messages[0]["content"].startswith("Today's date is Sunday, 2026-07-12.")
    assert sample_profile.prompt in messages[0]["content"]
    assert messages[-1]["content"] == "[User]: hello"


def test_build_messages_no_timestamps_no_brackets(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    history = [
        {"role": "user", "text": "hi", "speaker": "User"},
    ]
    messages = provider.build_messages(
        payload, sample_profile, history=history, today=""
    )

    user_msg = next(m for m in messages if m["role"] == "user" and "hi" in m["content"])
    assert user_msg["content"] == "[User]: hi"
    assert messages[-1]["content"] == "[User]: hello"


def test_build_messages_is_always_single_system_message(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_messages(payload, sample_profile, history=[], today="Sunday, 2026-07-12")

    # The static prompt is the only system message; nothing (memory, time)
    # is ever appended as a second one.
    system_messages = [m for m in messages if m["role"] == "system"]
    assert len(system_messages) == 1
    assert sample_profile.prompt in system_messages[0]["content"]


@pytest.mark.asyncio
async def test_run_llm_returns_fallback_when_no_client(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_messages(payload, sample_profile, history=[])
    text, thinking, tool_calls = await provider.run_llm(messages)

    assert text == "no LLM configured"
    assert thinking is None
    assert tool_calls is None


@pytest.mark.asyncio
async def test_run_llm_returns_text(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
):
    provider = OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_client
    msg = make_message(content="  Hi there  ")
    mock_client.chat.completions.create = AsyncMock(return_value=make_response(msg))

    text, thinking, tool_calls = await provider.run_llm([{"role": "user", "content": "hi"}], profile=sample_profile)

    assert text == "Hi there"
    assert thinking is None
    assert tool_calls is None


@pytest.mark.asyncio
async def test_run_llm_executes_tool_call(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
    memory_service: MemoryService,
):
    provider = OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_client

    tc = MagicMock()
    tc.id = "tc1"
    tc.function.name = "recall_topic"
    tc.function.arguments = json.dumps({"query": "food preferences"})

    first_msg = make_message(tool_calls=[tc])
    second_msg = make_message(content="Done")
    mock_client.chat.completions.create = AsyncMock(side_effect=[make_response(first_msg), make_response(second_msg)])

    memory_service.recall_topic = AsyncMock(return_value="found: pizza")

    text, thinking, tool_calls = await provider.run_llm(
        [{"role": "user", "content": "hi"}], speaker_id="spk1", profile=sample_profile
    )

    assert text == "Done"
    assert tool_calls is not None
    assert tool_calls[0]["name"] == "recall_topic"
    assert "meta" not in tool_calls[0], "a plain-string tool result carries no meta"
    memory_service.recall_topic.assert_awaited_once()


def test_split_tool_result_normalizes_str_and_toolresult():
    from llm.base import _split_tool_result
    from tool_results import ToolResult

    assert _split_tool_result("plain") == ("plain", None)
    assert _split_tool_result(ToolResult("t", {"a": 1})) == ("t", {"a": 1})
    # Empty meta collapses to None so it never lands on the tool-call record.
    assert _split_tool_result(ToolResult("t")) == ("t", None)


@pytest.mark.asyncio
async def test_run_llm_carries_tool_result_meta(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
    pipeline_service: PipelineService,
):
    from tool_results import ToolResult

    provider = OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_client

    tc = MagicMock()
    tc.id = "tc1"
    tc.function.name = "set_speaker_name"
    tc.function.arguments = json.dumps({"name": "Bob"})

    first_msg = make_message(tool_calls=[tc])
    second_msg = make_message(content="Nice to meet you, Bob.")
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[make_response(first_msg), make_response(second_msg)]
    )
    pipeline_service.set_speaker_name = AsyncMock(
        return_value=ToolResult(
            text="speaker named: Bob",
            meta={"merged": True, "canonical_id": "canon-9"},
        )
    )

    _text, _thinking, tool_calls = await provider.run_llm(
        [{"role": "user", "content": "i'm Bob"}],
        speaker_id="spk1",
        speaker_label="Unknown",
        profile=sample_profile,
    )

    assert tool_calls is not None
    entry = next(t for t in tool_calls if t["name"] == "set_speaker_name")
    # Structured merge state reaches the finalize path; the model saw only text.
    assert entry["meta"] == {"merged": True, "canonical_id": "canon-9"}
    assert entry["result"] == "speaker named: Bob"


@pytest.mark.asyncio
async def test_run_llm_logs_error_and_returns_fallback(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
    caplog,
):
    provider = OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_client

    class FakeError(Exception):
        def __init__(self, message, status_code, code, param, body):
            super().__init__(message)
            self.status_code = status_code
            self.code = code
            self.param = param
            self.body = body

    err = FakeError(
        "provider rejected reasoning",
        status_code=400,
        code="invalid_request_error",
        param="reasoning_effort",
        body={"error": {"message": "think value high not supported"}},
    )
    mock_client.chat.completions.create = AsyncMock(side_effect=err)

    with caplog.at_level("ERROR"):
        text, thinking, tool_calls = await provider.run_llm(
            [{"role": "user", "content": "hi"}], profile=sample_profile
        )

    assert text == "Sorry, trouble processing."
    assert "LLM failed" in caplog.text
    assert "provider rejected reasoning" in caplog.text
    assert thinking is None
    assert tool_calls is None


@pytest.mark.asyncio
async def test_openai_thinking_enabled_sends_reasoning_effort_and_extra_body(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
):
    provider = OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_client
    profile = thinking_profile(sample_profile)
    msg = make_message(content="ok", reasoning_content="step-by-step")
    mock_client.chat.completions.create = AsyncMock(return_value=make_response(msg))

    text, thinking, _ = await provider.run_llm(
        [{"role": "user", "content": "hi"}], profile=profile
    )

    call_kwargs = mock_client.chat.completions.create.await_args.kwargs
    assert call_kwargs["reasoning_effort"] == "high"
    assert call_kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert text == "ok"
    assert thinking == "step-by-step"


@pytest.mark.asyncio
async def test_ollama_thinking_enabled_sends_think_param(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_ollama_client: MagicMock,
):
    provider = OllamaProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_ollama_client
    profile = thinking_profile(sample_profile)
    msg = make_ollama_message(content="ok", thinking="ollama reasoning")
    mock_ollama_client.chat = AsyncMock(return_value=make_ollama_response(msg))

    text, thinking, _ = await provider.run_llm(
        [{"role": "user", "content": "hi"}], profile=profile
    )

    call_kwargs = mock_ollama_client.chat.await_args.kwargs
    assert call_kwargs["think"] == "high"
    assert "reasoning_effort" not in call_kwargs
    assert "extra_body" not in call_kwargs
    assert text == "ok"
    assert thinking == "ollama reasoning"


@pytest.mark.asyncio
async def test_ollama_thinking_disabled_sends_think_false(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_ollama_client: MagicMock,
):
    provider = OllamaProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_ollama_client
    msg = make_ollama_message(content="ok")
    mock_ollama_client.chat = AsyncMock(return_value=make_ollama_response(msg))

    text, thinking, _ = await provider.run_llm(
        [{"role": "user", "content": "hi"}], profile=sample_profile
    )

    call_kwargs = mock_ollama_client.chat.await_args.kwargs
    assert call_kwargs["think"] is False
    assert "reasoning_effort" not in call_kwargs
    assert "extra_body" not in call_kwargs
    assert text == "ok"
    assert thinking is None


class ScriptedStreamProvider(LLMService):
    """Provider whose _complete_stream yields pre-scripted items per call."""

    def __init__(self, scripts, profile_repo, tool_service):
        super().__init__(profile_repo, tool_service)
        self.client = object()
        self._scripts = list(scripts)

    async def _complete(self, **kwargs) -> CompletionResult:
        raise AssertionError("_complete should not be called")

    async def _complete_stream(self, **kwargs):
        script = self._scripts.pop(0)
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield item

    def _make_tool_result_message(self, tool_call: ToolCallInfo, result: str) -> dict:
        return {"role": "tool", "content": result, "tool_name": tool_call.name}


class DefaultStreamProvider(LLMService):
    """Provider without a _complete_stream override, to exercise the base default."""

    def __init__(self, result, profile_repo, tool_service):
        super().__init__(profile_repo, tool_service)
        self.client = object()
        self._result = result

    async def _complete(self, **kwargs) -> CompletionResult:
        return self._result

    def _make_tool_result_message(self, tool_call: ToolCallInfo, result: str) -> dict:
        return {"role": "tool", "content": result, "tool_name": tool_call.name}


async def collect_events(gen) -> list[dict]:
    return [event async for event in gen]


def make_async_stream(items):
    async def gen():
        for item in items:
            yield item

    return gen()


@pytest.mark.asyncio
async def test_run_llm_stream_no_client(sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    events = await collect_events(provider.run_llm_stream([{"role": "user", "content": "hi"}]))

    assert [e["type"] for e in events] == ["delta", "final"]
    assert events[0]["text"] == "no LLM configured"
    assert events[1]["text"] == "no LLM configured"


@pytest.mark.asyncio
async def test_run_llm_stream_deltas_then_final(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
):
    result = CompletionResult(
        text="Hello world.", thinking="hidden", tool_calls=None, raw_message={"role": "assistant"}
    )
    provider = ScriptedStreamProvider(
        [[TextDelta("Hello "), TextDelta("world."), result]],
        mock_profile_repo,
        tool_service,
    )
    events = await collect_events(
        provider.run_llm_stream([{"role": "user", "content": "hi"}], profile=sample_profile)
    )

    assert [e["type"] for e in events] == ["delta", "delta", "final"]
    assert events[0]["text"] == "Hello "
    assert events[1]["text"] == "world."
    final = events[-1]
    assert final["text"] == "Hello world."
    assert final["text"] == "".join(e["text"] for e in events[:-1]).strip()
    assert final["thinking"] == "hidden"
    assert final["tool_calls"] is None


@pytest.mark.asyncio
async def test_run_llm_stream_default_impl_emits_full_text_as_one_delta(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
):
    result = CompletionResult(
        text="  Complete answer  ", thinking=None, tool_calls=None, raw_message={"role": "assistant"}
    )
    provider = DefaultStreamProvider(result, mock_profile_repo, tool_service)
    events = await collect_events(
        provider.run_llm_stream([{"role": "user", "content": "hi"}], profile=sample_profile)
    )

    assert [e["type"] for e in events] == ["delta", "final"]
    assert events[0]["text"] == "Complete answer"
    assert events[1]["text"] == "Complete answer"


@pytest.mark.asyncio
async def test_run_llm_stream_tool_loop(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    memory_service: MemoryService,
):
    tool_turn = CompletionResult(
        text="",
        thinking=None,
        tool_calls=[ToolCallInfo(id="tc1", name="recall_topic", arguments={"query": "food"})],
        raw_message={"role": "assistant", "tool_calls": []},
    )
    final_turn = CompletionResult(
        text="Done", thinking=None, tool_calls=None, raw_message={"role": "assistant"}
    )
    provider = ScriptedStreamProvider(
        [[tool_turn], [TextDelta("Done"), final_turn]],
        mock_profile_repo,
        tool_service,
    )
    memory_service.recall_topic = AsyncMock(return_value="found: pizza")

    events = await collect_events(
        provider.run_llm_stream(
            [{"role": "user", "content": "hi"}], speaker_id="spk1", profile=sample_profile
        )
    )

    assert [e["type"] for e in events] == ["tool_call", "delta", "final"]
    assert events[0]["name"] == "recall_topic"
    assert events[0]["result"] == "found: pizza"
    assert events[1]["text"] == "Done"
    final = events[-1]
    assert final["text"] == "Done"
    assert final["tool_calls"][0]["name"] == "recall_topic"
    memory_service.recall_topic.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_llm_stream_error_yields_fallback_final(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
):
    provider = ScriptedStreamProvider(
        [[TextDelta("Partial "), RuntimeError("boom")]],
        mock_profile_repo,
        tool_service,
    )
    events = await collect_events(
        provider.run_llm_stream([{"role": "user", "content": "hi"}], profile=sample_profile)
    )

    assert [e["type"] for e in events] == ["delta", "delta", "final"]
    assert events[1]["text"] == "Sorry, trouble processing."
    # final text covers everything that was spoken
    assert events[-1]["text"] == "Partial  Sorry, trouble processing.".strip()


@pytest.mark.asyncio
async def test_ollama_complete_stream_yields_deltas_excludes_thinking(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_ollama_client: MagicMock,
):
    provider = OllamaProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_ollama_client
    profile = thinking_profile(sample_profile)
    parts = [
        make_ollama_response(make_ollama_message(content="", thinking="let me think")),
        make_ollama_response(make_ollama_message(content="Hello ")),
        make_ollama_response(make_ollama_message(content="there.", thinking=" more")),
    ]
    mock_ollama_client.chat = AsyncMock(return_value=make_async_stream(parts))

    events = await collect_events(
        provider.run_llm_stream([{"role": "user", "content": "hi"}], profile=profile)
    )

    call_kwargs = mock_ollama_client.chat.await_args.kwargs
    assert call_kwargs["stream"] is True
    assert call_kwargs["think"] == "high"
    assert [e["type"] for e in events] == ["delta", "delta", "final"]
    assert events[0]["text"] == "Hello "
    assert events[1]["text"] == "there."
    assert events[-1]["text"] == "Hello there."
    assert events[-1]["thinking"] == "let me think more"


@pytest.mark.asyncio
async def test_openai_complete_stream_accumulates_tool_call_fragments(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
    memory_service: MemoryService,
):
    provider = OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_client

    def make_chunk(content=None, reasoning=None, tool_calls=None):
        delta = MagicMock()
        delta.content = content
        delta.reasoning_content = reasoning
        delta.tool_calls = tool_calls
        chunk = MagicMock()
        chunk.choices = [MagicMock(delta=delta)]
        return chunk

    def make_tc_fragment(index, id=None, name=None, arguments=None):
        tc = MagicMock()
        tc.index = index
        tc.id = id
        tc.function = MagicMock()
        tc.function.name = name
        tc.function.arguments = arguments
        return tc

    first_stream = [
        make_chunk(tool_calls=[make_tc_fragment(0, id="tc1", name="recall_topic", arguments='{"que')]),
        make_chunk(tool_calls=[make_tc_fragment(0, arguments='ry": "food"}')]),
    ]
    second_stream = [
        make_chunk(content="All "),
        make_chunk(content="done."),
    ]
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[make_async_stream(first_stream), make_async_stream(second_stream)]
    )
    memory_service.recall_topic = AsyncMock(return_value="found: pizza")

    events = await collect_events(
        provider.run_llm_stream(
            [{"role": "user", "content": "hi"}], speaker_id="spk1", profile=sample_profile
        )
    )

    call_kwargs = mock_client.chat.completions.create.await_args.kwargs
    assert call_kwargs["stream"] is True
    assert [e["type"] for e in events] == ["tool_call", "delta", "delta", "final"]
    assert events[0]["name"] == "recall_topic"
    assert json.loads(events[0]["arguments"]) == {"query": "food"}
    assert events[-1]["text"] == "All done."
    memory_service.recall_topic.assert_awaited_once()


@pytest.mark.asyncio
async def test_ollama_reads_thinking_field(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_ollama_client: MagicMock,
):
    provider = OllamaProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )
    provider.client = mock_ollama_client
    profile = thinking_profile(sample_profile)
    msg = make_ollama_message(content="ok", thinking="native thinking")
    mock_ollama_client.chat = AsyncMock(return_value=make_ollama_response(msg))

    _, thinking, _ = await provider.run_llm(
        [{"role": "user", "content": "hi"}], profile=profile
    )

    assert thinking == "native thinking"
