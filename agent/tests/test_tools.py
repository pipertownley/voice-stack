"""Tests for ToolService."""

import pytest

from config import AgentProfile
from tools import ToolService


@pytest.fixture
def tool_service(memory_service, pipeline_service) -> ToolService:
    return ToolService(memory_service=memory_service, pipeline_service=pipeline_service)


@pytest.fixture
def restricted_profile(sample_profile: AgentProfile) -> AgentProfile:
    sample_profile.allowed_tools = ["remember_fact", "set_speaker_name"]
    return sample_profile


def test_get_profile_tools_filters_by_allowed_tools(tool_service, restricted_profile) -> None:
    tools = tool_service.get_profile_tools(restricted_profile)

    names = {t["function"]["name"] for t in tools}
    assert names == {"remember_fact", "set_speaker_name"}


def test_get_profile_tools_returns_all_when_none_allowed(tool_service, sample_profile) -> None:
    sample_profile.allowed_tools = None
    tools = tool_service.get_profile_tools(sample_profile)

    names = {t["function"]["name"] for t in tools}
    assert "remember_fact" in names
    assert "recall_fact" in names
    assert "set_speaker_name" in names


def test_make_tool_map_keys(tool_service, sample_profile) -> None:
    tool_map = tool_service.make_tool_map("spk-1", sample_profile)

    assert "remember_fact" in tool_map
    assert "recall_fact" in tool_map
    assert "recall_all_facts" in tool_map
    assert "recall_conversation" in tool_map
    assert "set_speaker_name" in tool_map


@pytest.mark.asyncio
async def test_make_tool_map_runs_remember_fact(tool_service, sample_profile, memory_service) -> None:
    from unittest.mock import AsyncMock

    memory_service.remember_fact = AsyncMock(return_value="stored")
    tool_map = tool_service.make_tool_map("spk-1", sample_profile)

    result = await tool_map["remember_fact"]({"key": "k", "content": "v", "category": "c", "scope": "s"})

    assert result == "stored"
    memory_service.remember_fact.assert_awaited_once_with("k", "v", "c", "s", "spk-1", sample_profile.id)
