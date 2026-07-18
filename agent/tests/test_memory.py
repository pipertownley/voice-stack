"""Tests for the MemoryService client."""

from unittest.mock import MagicMock

import pytest

from memory import MemoryService


@pytest.fixture
def memory_service(mock_http_client) -> MemoryService:
    return MemoryService(
        http_client=mock_http_client,
        memory_url="http://memory",
    )


def _response(json_data, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


async def test_save_conversation_turns_groups_by_speaker(memory_service, mock_http_client) -> None:
    mock_http_client.post.return_value = _response({"saved": 2})

    await memory_service.save_conversation_turns(
        [
            {"role": "user", "text": "hi", "speaker": "Alice", "speaker_id": "spk-1"},
            {"role": "agent", "text": "hello", "reasoning": "greet"},
        ],
        agent_id="general",
        session_id="sess-1",
    )

    mock_http_client.post.assert_awaited_once()
    call = mock_http_client.post.await_args
    assert call.args[0] == "http://memory/speakers/spk-1/turns"
    payload = call.kwargs["json"]
    assert payload["session_id"] == "sess-1"
    assert "embeddings" not in payload
    assert payload["turns"][0]["role"] == "user"
    assert payload["turns"][0]["speaker_label"] == "Alice"
    assert payload["turns"][1]["role"] == "agent"
    assert payload["turns"][1]["reasoning"] == "greet"
    assert call.kwargs["headers"] == {"X-Agent-Id": "general"}


async def test_save_conversation_turns_skips_without_speaker(memory_service, mock_http_client) -> None:
    await memory_service.save_conversation_turns(
        [{"role": "agent", "text": "orphan reply"}],
        session_id="sess-1",
    )
    mock_http_client.post.assert_not_awaited()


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
