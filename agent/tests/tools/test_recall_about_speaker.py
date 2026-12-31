from unittest.mock import AsyncMock

from tools.recall_about_speaker import recall_about_speaker


async def test_recall_about_speaker_sends_entity_and_empty_relation(deps, ctx, memory_service):
    """The tool signature uses None for absent arguments; the memory client's
    query builder reads empty strings. The translation happens here."""
    memory_service.get_context = AsyncMock(return_value="The speaker's name is Quillsworth.")

    result = await recall_about_speaker(ctx, entity="fishing")

    assert result == "The speaker's name is Quillsworth."
    memory_service.get_context.assert_awaited_once_with("spk-1", "", "fishing")


async def test_recall_about_speaker_with_neither_argument_asks_for_everything(deps, ctx, memory_service):
    memory_service.get_context = AsyncMock(return_value="everything")

    await recall_about_speaker(ctx)

    memory_service.get_context.assert_awaited_once_with("spk-1", "", "")


async def test_recall_about_speaker_without_a_speaker(deps, ctx, memory_service):
    deps.speaker_id = None
    memory_service.get_context = AsyncMock()

    assert await recall_about_speaker(ctx) == "no speaker identified"
    memory_service.get_context.assert_not_awaited()


async def test_recall_about_speaker_reports_an_empty_graph(deps, ctx, memory_service):
    memory_service.get_context = AsyncMock(return_value="")

    assert await recall_about_speaker(ctx) == "nothing stored about this speaker yet"
