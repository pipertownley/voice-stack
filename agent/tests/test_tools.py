"""Tests for ToolService."""

import pytest

from config import AgentProfile
from tools import ToolService


@pytest.fixture
def tool_service(memory_service, pipeline_service, tmp_path) -> ToolService:
    from notes import NotesService
    from web_tools import WebService

    return ToolService(
        memory_service=memory_service,
        pipeline_service=pipeline_service,
        web_service=WebService(),
        notes_service=NotesService(tmp_path / "notes"),
    )


@pytest.fixture
def restricted_profile(sample_profile: AgentProfile) -> AgentProfile:
    sample_profile.allowed_tools = ["recall_topic", "set_speaker_name"]
    return sample_profile


def test_get_profile_tools_filters_by_allowed_tools(tool_service, restricted_profile) -> None:
    tools = tool_service.get_profile_tools(restricted_profile)

    names = {t["function"]["name"] for t in tools}
    assert names == {"recall_topic", "set_speaker_name"}


def test_get_profile_tools_returns_all_when_none_allowed(tool_service, sample_profile) -> None:
    sample_profile.allowed_tools = None
    tools = tool_service.get_profile_tools(sample_profile)

    names = {t["function"]["name"] for t in tools}
    assert "recall_topic" in names
    assert "set_speaker_name" in names


def test_get_profile_tools_omits_set_name_for_known_speaker(tool_service, sample_profile) -> None:
    sample_profile.allowed_tools = None
    tools = tool_service.get_profile_tools(sample_profile, speaker_label="Piper")

    names = {t["function"]["name"] for t in tools}
    assert "set_speaker_name" not in names
    assert "recall_topic" in names


def test_make_tool_map_keys(tool_service, sample_profile) -> None:
    tool_map = tool_service.make_tool_map("spk-1", sample_profile)

    assert "recall_topic" in tool_map
    assert "set_speaker_name" in tool_map


@pytest.mark.asyncio
async def test_make_tool_map_runs_recall_topic(tool_service, sample_profile, memory_service) -> None:
    from unittest.mock import AsyncMock

    memory_service.recall_topic = AsyncMock(return_value="results")
    tool_map = tool_service.make_tool_map("spk-1", sample_profile)

    result = await tool_map["recall_topic"]({"query": "food"})

    assert result == "results"
    memory_service.recall_topic.assert_awaited_once_with("food", "spk-1")


@pytest.mark.asyncio
async def test_recall_about_speaker_returns_context(tool_service, sample_profile, memory_service) -> None:
    from unittest.mock import AsyncMock

    memory_service.get_context = AsyncMock(return_value="The speaker's name is Piper.")
    tool_map = tool_service.make_tool_map("spk-1", sample_profile)

    result = await tool_map["recall_about_speaker"]({"entity": "fishing"})

    assert result == "The speaker's name is Piper."
    # relation and entity both reach the service; entity here, relation empty.
    memory_service.get_context.assert_awaited_once_with("spk-1", "", "fishing")


@pytest.mark.asyncio
async def test_recall_about_speaker_no_speaker(tool_service, sample_profile) -> None:
    tool_map = tool_service.make_tool_map(None, sample_profile)
    result = await tool_map["recall_about_speaker"]({})
    assert result == "no speaker identified"
