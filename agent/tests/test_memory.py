"""Tests for MemoryService."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from memory import MemoryService


def _response(text: str = "ok", json_data: dict | list | None = None) -> MagicMock:
    resp = MagicMock()
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else {}
    resp.raise_for_status.return_value = None
    return resp


@pytest.fixture
def memory_service(mock_http_client, mock_embed_service) -> MemoryService:
    return MemoryService(
        http_client=mock_http_client,
        embed_service=mock_embed_service,
        ai_memory_url="http://memory",
    )


@pytest.mark.asyncio
async def test_remember_fact_hits_per_speaker_endpoint(memory_service, mock_http_client, mock_embed_service) -> None:
    mock_http_client.post = AsyncMock(return_value=_response("saved"))

    result = await memory_service.remember_fact(
        key="name",
        content="Alice",
        category="identity",
        scope="person",
        speaker_id="spk-1",
        agent_id="agent-1",
    )

    assert result == "remembered: name"
    mock_embed_service.embed_text.assert_awaited_once_with("name: Alice")
    mock_http_client.post.assert_awaited_once_with(
        "http://memory/speakers/spk-1/memories",
        json={
            "key": "name",
            "content": "Alice",
            "category": "identity",
            "scope": "person",
            "embedding": [0.1, 0.2, 0.3],
        },
        headers={"X-Agent-Id": "agent-1"},
    )


@pytest.mark.asyncio
async def test_remember_fact_no_speaker(memory_service) -> None:
    result = await memory_service.remember_fact("k", "v", "c", "s", "", "a")
    assert result == "no speaker to associate fact with"


@pytest.mark.asyncio
async def test_recall_fact_searches_and_formats(memory_service, mock_http_client) -> None:
    mock_http_client.post = AsyncMock(
        return_value=_response(
            json_data=[
                {"distance": 0.1, "key": "name", "content": "Alice", "category": "identity"},
                {"distance": 0.3, "key": "city", "content": "Paris", "category": "general"},
            ]
        )
    )

    result = await memory_service.recall_fact("what is the name", "spk-1", "agent-1")

    assert "name: Alice" in result
    assert "city: Paris" in result
    mock_http_client.post.assert_awaited_once_with(
        "http://memory/speakers/spk-1/memories/search",
        json={"query_embedding": [0.1, 0.2, 0.3], "limit": 5},
        headers={"X-Agent-Id": "agent-1"},
    )


@pytest.mark.asyncio
async def test_recall_fact_no_matches(memory_service, mock_http_client) -> None:
    mock_http_client.post = AsyncMock(return_value=_response(json_data=[]))

    result = await memory_service.recall_fact("missing", "spk-1", "agent-1")

    assert result == "no matching memories found"


@pytest.mark.asyncio
async def test_recall_all_facts_lists(memory_service, mock_http_client) -> None:
    mock_http_client.get = AsyncMock(
        return_value=_response(
            json_data=[
                {"key": "a", "content": "1"},
                {"key": "b", "content": "2"},
            ]
        )
    )

    result = await memory_service.recall_all_facts("spk-1", "agent-1")

    assert "a: 1" in result
    assert "b: 2" in result
    mock_http_client.get.assert_awaited_once_with(
        "http://memory/speakers/spk-1/memories",
        headers={"X-Agent-Id": "agent-1"},
    )


@pytest.mark.asyncio
async def test_recall_conversation_searches_turns(memory_service, mock_http_client) -> None:
    mock_http_client.post = AsyncMock(
        return_value=_response(
            json_data=[
                {"score": 0.9, "role": "user", "text": "hi", "speaker_label": "user"},
            ]
        )
    )

    result = await memory_service.recall_conversation("hi", "spk-1")

    assert "[user]: hi" in result
    mock_http_client.post.assert_awaited_once_with(
        "http://memory/speakers/spk-1/turns/search",
        json={"query_embedding": [0.1, 0.2, 0.3], "limit": 10},
        headers={"X-Agent-Id": "agent"},
    )


@pytest.mark.asyncio
async def test_save_conversation_turns_groups_by_speaker(memory_service, mock_http_client, mock_embed_service) -> None:
    mock_http_client.post = AsyncMock(return_value=_response("saved"))
    turns = [
        {"role": "user", "speaker_id": "spk-1", "text": "hi"},
        {"role": "agent", "text": "hello"},
        {"role": "user", "speaker_id": "spk-1", "text": "bye"},
    ]

    result = await memory_service.save_conversation_turns(turns, "agent-1")

    assert result is None
    mock_embed_service.embed_conversation_turns.assert_awaited_once()
    mock_http_client.post.assert_awaited_once()
    call = mock_http_client.post.call_args
    assert call.kwargs["headers"] == {"X-Agent-Id": "agent-1"}
    payload = call.kwargs["json"]
    assert payload["session_id"] == "_session_"
    assert len(payload["turns"]) == 3
    assert payload["turns"][0]["speaker_id"] == "spk-1"
    assert payload["turns"][0]["text"] == "hi"
    assert payload["turns"][0]["role"] == "user"
    assert payload["turns"][1]["text"] == "hello"
    assert payload["turns"][1]["role"] == "agent"
    assert payload["turns"][2]["text"] == "bye"
    assert payload["turns"][2]["role"] == "user"


@pytest.mark.asyncio
async def test_load_conversation_formats_turns(memory_service, mock_http_client) -> None:
    mock_http_client.get = AsyncMock(
        return_value=_response(
            json_data=[
                {"role": "user", "text": "hi", "speaker_label": "user"},
                {"role": "agent", "text": "hello", "speaker_label": "__agent__"},
            ]
        )
    )

    result = await memory_service.load_conversation("spk-1")

    assert result == "[user]: hi\n[Agent]: hello"
    mock_http_client.get.assert_awaited_once_with(
        "http://memory/speakers/spk-1/turns",
        params={"limit": 50},
        headers={"X-Agent-Id": "agent"},
    )


@pytest.mark.asyncio
async def test_get_undreamed_turns_returns_tuple_with_created_at(memory_service, mock_http_client) -> None:
    mock_http_client.get = AsyncMock(
        return_value=_response(
            json_data=[
                {"role": "user", "text": "hi", "speaker_label": "Alice", "created_at": "2025-01-01T10:00:00Z"},
                {"role": "agent", "text": "hello", "speaker_label": None, "created_at": "2025-01-01T10:01:00Z"},
            ]
        )
    )

    turns_text, last_created_at = await memory_service.get_undreamed_turns("spk-1")

    assert turns_text == "[Alice]: hi\n[Agent]: hello"
    assert last_created_at == "2025-01-01T10:01:00Z"


@pytest.mark.asyncio
async def test_get_undreamed_turns_empty_returns_empty_tuple(memory_service, mock_http_client) -> None:
    mock_http_client.get = AsyncMock(return_value=_response(json_data=[]))

    turns_text, last_created_at = await memory_service.get_undreamed_turns("spk-1")

    assert turns_text == ""
    assert last_created_at is None


@pytest.mark.asyncio
async def test_save_conversation_turns_missing_speaker_id_not_misattributed(
    memory_service, mock_http_client, mock_embed_service
) -> None:
    mock_http_client.post = AsyncMock(return_value=_response("saved"))
    turns = [
        {"role": "user", "speaker_id": "spk-1", "text": "hi"},
        {"role": "agent", "text": "hello"},
        {"role": "user", "text": "no speaker here"},
        {"role": "agent", "text": "orphan response"},
        {"role": "user", "speaker_id": "spk-2", "text": "bye"},
        {"role": "agent", "text": "see you"},
    ]

    await memory_service.save_conversation_turns(turns, "agent-1")

    assert mock_http_client.post.await_count == 2
    calls = mock_http_client.post.call_args_list

    first_payload = calls[0].kwargs["json"]
    assert first_payload["turns"][0]["speaker_id"] == "spk-1"
    assert len(first_payload["turns"]) == 2

    second_payload = calls[1].kwargs["json"]
    assert second_payload["turns"][0]["speaker_id"] == "spk-2"
    assert len(second_payload["turns"]) == 2
