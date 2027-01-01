from unittest.mock import AsyncMock

from tools.recall_topic import recall_topic


async def test_recall_topic_passes_the_speaker_through(deps, ctx, memory_service):
    memory_service.recall_topic = AsyncMock(return_value="results")

    assert await recall_topic(ctx, query="food") == "results"
    memory_service.recall_topic.assert_awaited_once_with("food", "spk-1")
