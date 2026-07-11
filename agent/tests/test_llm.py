"""Tests for the LLM service."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from config import AgentProfile
from llm import LLMService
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
    msg.tool_calls = kwargs.get("tool_calls")
    return msg


def make_response(message: MagicMock) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock(message=message)]
    return resp


def test_build_prompt_system_only(payload: SegmentPayload, sample_profile: AgentProfile):
    llm_service = LLMService(client=None, profile_repo=MagicMock(), tool_service=MagicMock())
    messages = llm_service.build_prompt(payload, sample_profile, previous="", history=[])

    assert messages[0]["role"] == "system"
    assert sample_profile.prompt in messages[0]["content"]
    assert messages[-1]["role"] == "user"
    assert "[User]: hello" in messages[-1]["content"]


def test_build_prompt_includes_history(payload: SegmentPayload, sample_profile: AgentProfile):
    llm_service = LLMService(client=None, profile_repo=MagicMock(), tool_service=MagicMock())
    history = [
        {"role": "user", "text": " earlier", "speaker": "User"},
        {"role": "agent", "text": " reply", "reasoning": "because"},
    ]
    messages = llm_service.build_prompt(payload, sample_profile, previous="prev", history=history)

    assert any("prev" in m.get("content", "") for m in messages)
    assert any(m.get("role") == "assistant" and m.get("reasoning_content") == "because" for m in messages)


@pytest.mark.asyncio
async def test_run_llm_returns_fallback_when_no_client(payload: SegmentPayload, sample_profile: AgentProfile):
    llm_service = LLMService(client=None, profile_repo=MagicMock(), tool_service=MagicMock())
    messages = llm_service.build_prompt(payload, sample_profile, previous="", history=[])
    text, thinking, tool_calls = await llm_service.run_llm(messages)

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
    llm_service = LLMService(
        client=mock_client,
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
    )
    msg = make_message(content="  Hi there  ")
    mock_client.chat.completions.create = AsyncMock(return_value=make_response(msg))

    text, thinking, tool_calls = await llm_service.run_llm([{"role": "user", "content": "hi"}], profile=sample_profile)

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
    llm_service = LLMService(
        client=mock_client,
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
    )

    tc = MagicMock()
    tc.id = "tc1"
    tc.function.name = "remember_fact"
    tc.function.arguments = json.dumps({"key": "name", "content": "Alice", "category": "personal", "scope": "speaker"})

    first_msg = make_message(tool_calls=[tc])
    second_msg = make_message(content="Done")
    mock_client.chat.completions.create = AsyncMock(side_effect=[make_response(first_msg), make_response(second_msg)])

    memory_service.remember_fact = AsyncMock(return_value="saved")

    text, thinking, tool_calls = await llm_service.run_llm(
        [{"role": "user", "content": "hi"}], speaker_id="spk1", profile=sample_profile
    )

    assert text == "Done"
    assert tool_calls is not None
    assert tool_calls[0]["name"] == "remember_fact"
    memory_service.remember_fact.assert_awaited_once()


class ReasoningError(Exception):
    status_code = 400

    def __str__(self) -> str:
        return 'think value "high" is not supported for this model'


@pytest.mark.asyncio
async def test_run_llm_retries_without_reasoning_on_model_error(
    mock_profile_repo: MagicMock,
    tool_service: ToolService,
    sample_profile: AgentProfile,
    mock_client: MagicMock,
):
    llm_service = LLMService(
        client=mock_client,
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
    )
    msg = make_message(content="ok")
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[ReasoningError(), make_response(msg)]
    )

    text, thinking, tool_calls = await llm_service.run_llm(
        [{"role": "user", "content": "hi"}], profile=sample_profile
    )

    assert text == "ok"
    assert thinking is None
    assert tool_calls is None
    assert mock_client.chat.completions.create.await_count == 2
