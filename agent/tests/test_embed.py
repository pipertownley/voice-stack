"""Tests for EmbedService."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from clients import HttpClient
from embed import EmbedService


@pytest.fixture
def embed_service() -> EmbedService:
    client = HttpClient()
    client._client = MagicMock()
    client.post = AsyncMock()
    return EmbedService(
        http_client=client,
        ollama_url="http://ollama",
        embed_model="nomic",
        cache_size=2,
    )


def _response(embedding: list[float]) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = {"embedding": embedding}
    resp.raise_for_status.return_value = None
    return resp


@pytest.mark.asyncio
async def test_embed_text_calls_ollama(embed_service: EmbedService) -> None:
    embed_service.http_client.post = AsyncMock(return_value=_response([0.1, 0.2, 0.3]))

    result = await embed_service.embed_text("hello")

    assert result == [0.1, 0.2, 0.3]
    embed_service.http_client.post.assert_awaited_once_with(
        "http://ollama/api/embeddings",
        json={"model": "nomic", "prompt": "hello"},
        timeout=60.0,
    )


@pytest.mark.asyncio
async def test_embed_text_caches_result(embed_service: EmbedService) -> None:
    embed_service.http_client.post = AsyncMock(return_value=_response([0.4, 0.5]))

    first = await embed_service.embed_text("cache me")
    second = await embed_service.embed_text("cache me")

    assert first == second == [0.4, 0.5]
    assert embed_service.http_client.post.await_count == 1


@pytest.mark.asyncio
async def test_embed_text_returns_empty_on_failure(embed_service: EmbedService) -> None:
    embed_service.http_client.post = AsyncMock(side_effect=RuntimeError("boom"))

    result = await embed_service.embed_text("oops")

    assert result == []


@pytest.mark.asyncio
async def test_embed_conversation_turns_mutates_in_place(embed_service: EmbedService) -> None:
    embed_service.http_client.post = AsyncMock(return_value=_response([0.9]))
    turns = [
        {"role": "user", "text": "hi"},
        {"role": "assistant", "text": "hello"},
    ]

    await embed_service.embed_conversation_turns(turns)

    assert turns[0]["embedding"] == [0.9]
    assert turns[1]["embedding"] == [0.9]
