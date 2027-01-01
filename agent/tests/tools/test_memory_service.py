"""Tests for model-invoked speaker memory operations."""

from unittest.mock import MagicMock

import pytest

from tools.memory import MemoryToolService


@pytest.fixture
def memory_service(mock_http_client) -> MemoryToolService:
    return MemoryToolService(
        http_client=mock_http_client,
        memory_url="http://memory",
    )


def _response(json_data, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


async def test_recall_topic_sends_text_query(memory_service, mock_http_client) -> None:
    mock_http_client.post.return_value = _response(
        [
            {"role": "user", "speaker_label": "Alice", "text": "I love pizza"},
            {"role": "agent", "speaker_label": None, "text": "noted!"},
        ]
    )

    result = await memory_service.recall_topic("pizza", "spk-1")

    call = mock_http_client.post.await_args
    assert call.args[0] == "http://memory/speakers/spk-1/turns/search"
    assert call.kwargs["json"] == {"query": "pizza", "limit": 10}
    assert "[Alice]: I love pizza" in result
    assert "[Agent]: noted!" in result


async def test_recall_topic_no_speaker(memory_service, mock_http_client) -> None:
    result = await memory_service.recall_topic("pizza", None)
    assert result == "no speaker to search turns for"
    mock_http_client.post.assert_not_awaited()


async def test_recall_topic_no_matches(memory_service, mock_http_client) -> None:
    mock_http_client.post.return_value = _response([])
    result = await memory_service.recall_topic("nothing", "spk-1")
    assert result == "no matching conversation turns found"


async def test_get_context_fetches_and_unwraps(memory_service, mock_http_client) -> None:
    mock_http_client.get.return_value = _response({"context": "The speaker's name is Alice."})

    result = await memory_service.get_context("spk-1", relation="works_as")

    call = mock_http_client.get.await_args
    assert call.args[0] == "http://memory/speakers/spk-1/context"
    assert call.kwargs["params"] == {"relation": "works_as"}
    assert result == "The speaker's name is Alice."


async def test_get_context_no_speaker_returns_empty(memory_service, mock_http_client) -> None:
    result = await memory_service.get_context("")
    assert result == ""
    mock_http_client.get.assert_not_awaited()


async def test_get_context_error_returns_empty(memory_service, mock_http_client) -> None:
    mock_http_client.get.side_effect = RuntimeError("boom")
    result = await memory_service.get_context("spk-1", entity="hi")
    assert result == ""
