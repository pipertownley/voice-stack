"""Tests for LLM providers."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from config import AgentProfile
from llm import OllamaProvider, OpenAIProvider
from memory import MemoryService
from models import SegmentPayload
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


def test_build_context_system_only(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_context(payload, sample_profile, summary="", undreamed_turns="", history=[])

    assert messages[0]["role"] == "system"
    assert sample_profile.prompt in messages[0]["content"]
    assert messages[-1]["role"] == "user"
    assert "[User]: hello" in messages[-1]["content"]


def test_build_context_includes_history(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    history = [
        {"role": "user", "text": " earlier", "speaker": "User", "timestamp": "2026-07-12 06:15"},
        {"role": "agent", "text": " reply", "reasoning": "because", "timestamp": "2026-07-12 06:15"},
    ]
    messages = provider.build_context(payload, sample_profile, summary="prev", undreamed_turns="", history=history)

    assert "prev" not in messages[0]["content"]
    assert messages[1]["role"] == "system"
    assert "prev" in messages[1]["content"]
    user_msg = next(m for m in messages if m["role"] == "user" and "earlier" in m["content"])
    assert "[2026-07-12 06:15]" in user_msg["content"]
    assistant_msg = next(m for m in messages if m["role"] == "assistant")
    assert "[2026-07-12 06:15]" in assistant_msg["content"]
    assert any(m.get("role") == "assistant" and m.get("reasoning_content") == "because" for m in messages)


def test_build_context_includes_now_in_current_message(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_context(
        payload, sample_profile, summary="", undreamed_turns="", history=[], now="2026-07-12 06:17"
    )

    assert "[2026-07-12 06:17] [User]: hello" in messages[-1]["content"]


def test_build_context_no_timestamps_no_brackets(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    history = [
        {"role": "user", "text": "hi", "speaker": "User"},
    ]
    messages = provider.build_context(
        payload, sample_profile, summary="", undreamed_turns="", history=history, now=""
    )

    user_msg = next(m for m in messages if m["role"] == "user" and "hi" in m["content"])
    assert user_msg["content"] == "[User]: hi"
    assert messages[-1]["content"] == "[User]: hello"


def test_build_context_includes_undreamed_turns(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_context(
        payload, sample_profile, summary="", undreamed_turns="[Alice]: hi\n[Agent]: hello", history=[]
    )

    assert "## Recent conversation" not in messages[0]["content"]
    assert messages[1]["role"] == "system"
    assert "## Recent conversation" in messages[1]["content"]
    assert "[Alice]: hi" in messages[1]["content"]
    assert "[Agent]: hello" in messages[1]["content"]


def test_build_context_separates_context_from_profile(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_context(
        payload, sample_profile, summary="bio info", undreamed_turns="recent turns", history=[]
    )

    assert messages[0]["content"] == sample_profile.prompt
    assert messages[1]["role"] == "system"
    assert "bio info" in messages[1]["content"]
    assert "recent turns" in messages[1]["content"]


def test_build_context_no_context_single_system_message(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_context(payload, sample_profile, summary="", undreamed_turns="", history=[])

    system_messages = [m for m in messages if m["role"] == "system"]
    assert len(system_messages) == 1
    assert system_messages[0]["content"] == sample_profile.prompt


@pytest.mark.asyncio
async def test_run_llm_returns_fallback_when_no_client(payload: SegmentPayload, sample_profile: AgentProfile):
    provider = OpenAIProvider(profile_repo=MagicMock(), tool_service=MagicMock(), base_url="")
    messages = provider.build_context(payload, sample_profile, summary="", undreamed_turns="", history=[])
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
    memory_service.recall_topic.assert_awaited_once()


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
