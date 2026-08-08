"""Tests for web conversion, result parsing, and network boundaries."""

from unittest.mock import AsyncMock

import pytest

from web_tools import WebService


@pytest.mark.asyncio
async def test_fetch_page_converts_html_to_markdown() -> None:
    service = WebService()
    service._get_public = AsyncMock(
        return_value=(
            b"<html><head><style>body { color: red }</style></head>"
            b"<body><h1>Title</h1><p>Read <a href='https://example.com/a'>this</a>.</p></body></html>",
            "text/html; charset=utf-8",
            "https://example.com/",
        )
    )

    result = await service.fetch_page({"url": "https://example.com"})

    assert result == "Source: https://example.com/\n\n# Title\n\nRead [this](https://example.com/a)."


def test_parse_duckduckgo_results() -> None:
    html = """
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example docs</a>
      <a class="result__snippet">Useful &amp; current.</a>
    </div>
    """

    assert WebService._parse_search_results(html, 5) == [
        "1. [Example docs](https://example.com/docs)\nUseful & current."
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1/private", "http://[::1]/private"],
)
async def test_fetch_rejects_local_urls(url: str) -> None:
    with pytest.raises(ValueError, match="private or local network"):
        await WebService._validate_public_url(url)


@pytest.mark.asyncio
async def test_fetch_rejects_non_web_url() -> None:
    with pytest.raises(ValueError, match="http or https"):
        await WebService._validate_public_url("file:///etc/passwd")
