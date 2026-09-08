"""Tool dispatch: what a tool call actually does with its arguments."""

from unittest.mock import AsyncMock

import pytest
from pydantic_ai import RunContext

import tools
from config import AgentProfile
from tool_results import ToolResult
from tools import RunDeps


def ctx(deps: RunDeps) -> RunContext[RunDeps]:
    return RunContext(deps=deps, model=None, usage=None)


@pytest.fixture
def deps(tool_service, sample_profile: AgentProfile) -> RunDeps:
    return RunDeps(tools=tool_service, profile=sample_profile, speaker_id="spk-1", speaker_label="User")


async def test_recall_topic_passes_the_speaker_through(deps, memory_service):
    memory_service.recall_topic = AsyncMock(return_value="results")

    assert await tools.recall_topic(ctx(deps), query="food") == "results"
    memory_service.recall_topic.assert_awaited_once_with("food", "spk-1")


async def test_recall_about_speaker_sends_entity_and_empty_relation(deps, memory_service):
    """The tool signature uses None for absent arguments; the memory client's
    query builder reads empty strings. The translation happens here."""
    memory_service.get_context = AsyncMock(return_value="The speaker's name is Quillsworth.")

    result = await tools.recall_about_speaker(ctx(deps), entity="fishing")

    assert result == "The speaker's name is Quillsworth."
    memory_service.get_context.assert_awaited_once_with("spk-1", "", "fishing")


async def test_recall_about_speaker_with_neither_argument_asks_for_everything(deps, memory_service):
    memory_service.get_context = AsyncMock(return_value="everything")

    await tools.recall_about_speaker(ctx(deps))

    memory_service.get_context.assert_awaited_once_with("spk-1", "", "")


async def test_recall_about_speaker_without_a_speaker(deps, memory_service):
    deps.speaker_id = None
    memory_service.get_context = AsyncMock()

    assert await tools.recall_about_speaker(ctx(deps)) == "no speaker identified"
    memory_service.get_context.assert_not_awaited()


async def test_recall_about_speaker_reports_an_empty_graph(deps, memory_service):
    memory_service.get_context = AsyncMock(return_value="")

    assert await tools.recall_about_speaker(ctx(deps)) == "nothing stored about this speaker yet"


async def test_remember_passes_relation_and_object(deps, memory_service):
    memory_service.remember = AsyncMock(return_value="remembered: works_as plumber")

    await tools.remember_about_speaker(ctx(deps), relation="works_as", object="plumber")

    memory_service.remember.assert_awaited_once_with("spk-1", "works_as", "plumber")


async def test_set_speaker_name_splits_text_from_bookkeeping(deps):
    """pipeline returns a ToolResult; the model may only see its text. The
    canonical id after a merge rides ToolReturn.metadata, which pydantic-ai
    keeps out of the tool message."""
    async def set_name(name, speaker_id=None):
        return ToolResult(text="speaker named: Quillsworth", meta={"canonical_id": "canon-1"})

    deps.tools.pipeline.set_speaker_name = set_name

    result = await tools.set_speaker_name(ctx(deps), name="Quillsworth")

    assert result.return_value == "speaker named: Quillsworth"
    assert result.metadata == {"canonical_id": "canon-1"}


async def test_set_speaker_name_passes_a_plain_string_straight_through(deps):
    async def set_name(name, speaker_id=None):
        return "no speaker to name"

    deps.tools.pipeline.set_speaker_name = set_name

    assert await tools.set_speaker_name(ctx(deps), name="Quillsworth") == "no speaker to name"


async def test_manage_notes_maps_absent_arguments_to_empty_strings(deps):
    """NotesService reads a dict of strings. None from an unfilled optional
    argument would become the string 'None' and create a note called None.md."""
    seen = {}

    async def manage(args):
        seen.update(args)
        return "no notes found"

    deps.tools.notes.manage = manage

    await tools.manage_notes(ctx(deps), action="list")

    assert seen == {"action": "list", "path": "", "content": ""}
