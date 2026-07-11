"""Tests for the HTTP client wrapper."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from clients import HttpClient


@pytest.mark.asyncio
async def test_http_client_lifecycle() -> None:
    client = HttpClient()
    with patch("httpx.AsyncClient") as mock_cls:
        mock_instance = MagicMock()
        mock_instance.aclose = AsyncMock()
        mock_cls.return_value = mock_instance
        await client.start()
        assert client.client is mock_instance
        await client.close()
        mock_instance.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_http_client_post_forwards() -> None:
    client = HttpClient()
    client._client = MagicMock()
    client._client.post = AsyncMock(return_value=MagicMock())
    await client.post("http://example.com", json={"x": 1})
    client._client.post.assert_awaited_once_with("http://example.com", json={"x": 1})
