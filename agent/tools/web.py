"""Public web fetching and keyless DuckDuckGo search."""

import asyncio
import ipaddress
import logging
import re
import socket
from html import unescape
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify

logger = logging.getLogger(__name__)

MAX_RESPONSE_BYTES = 1_000_000
MAX_MARKDOWN_CHARS = 40_000
MAX_REDIRECTS = 5
USER_AGENT = "voice-stack-agent/1.0"


class WebService:
    """Fetch public pages and search the public web."""

    def __init__(self, timeout: float = 15.0) -> None:
        self.timeout = timeout

    async def fetch_page(self, args: dict) -> str:
        url = str(args.get("url", "")).strip()
        try:
            body, content_type, final_url = await self._get_public(url)
            if "html" not in content_type.lower():
                return f"Source: {final_url}\n\n{body.decode('utf-8', errors='replace')[:MAX_MARKDOWN_CHARS]}"
            text = body.decode("utf-8", errors="replace")
            soup = BeautifulSoup(text, "html.parser")
            for node in soup(["script", "style", "noscript", "svg"]):
                node.decompose()
            converted = markdownify(
                str(soup),
                heading_style="ATX",
            )
            converted = re.sub(r"\n{3,}", "\n\n", converted).strip()
            if len(converted) > MAX_MARKDOWN_CHARS:
                converted = converted[:MAX_MARKDOWN_CHARS] + "\n\n[content truncated]"
            return f"Source: {final_url}\n\n{converted}"
        except Exception as exc:
            logger.warning("web page fetch failed for %s: %s", url, exc)
            return f"web page fetch failed: {exc}"

    async def search(self, args: dict) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            return "search query is required"
        limit = min(max(int(args.get("limit", 5)), 1), 10)
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=False,
            ) as client:
                response = await client.get("https://html.duckduckgo.com/html/", params={"q": query})
                response.raise_for_status()
            results = self._parse_search_results(response.text, limit)
            return "\n\n".join(results) if results else "no search results found"
        except Exception as exc:
            logger.warning("web search failed for %r: %s", query, exc)
            return f"web search failed: {exc}"

    async def _get_public(self, url: str) -> tuple[bytes, str, str]:
        current = url
        async with httpx.AsyncClient(
            timeout=self.timeout,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=False,
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                await self._validate_public_url(current)
                async with client.stream("GET", current) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise ValueError("redirect has no location")
                        current = urljoin(current, location)
                        continue
                    response.raise_for_status()
                    content_length = response.headers.get("content-length")
                    if content_length and int(content_length) > MAX_RESPONSE_BYTES:
                        raise ValueError("response is too large")
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_RESPONSE_BYTES:
                            raise ValueError("response is too large")
                        chunks.append(chunk)
                    return b"".join(chunks), response.headers.get("content-type", ""), str(response.url)
            raise ValueError("too many redirects")

    @staticmethod
    async def _validate_public_url(url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("URL must use http or https")
        try:
            addresses = await asyncio.get_running_loop().run_in_executor(
                None, lambda: socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
            )
        except socket.gaierror as exc:
            raise ValueError("host could not be resolved") from exc
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                raise ValueError("private or local network URLs are not allowed")

    @staticmethod
    def _parse_search_results(html: str, limit: int) -> list[str]:
        soup = BeautifulSoup(html, "html.parser")
        results: list[str] = []
        for node in soup.select(".result"):
            link = node.select_one(".result__a")
            if link is None:
                continue
            href = str(link.get("href", ""))
            parsed = urlparse(href)
            if parsed.netloc.endswith("duckduckgo.com"):
                href = unquote(parse_qs(parsed.query).get("uddg", [href])[0])
            title = link.get_text(" ", strip=True)
            snippet_node = node.select_one(".result__snippet")
            snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
            results.append(f"{len(results) + 1}. [{unescape(title)}]({href})\n{unescape(snippet)}".rstrip())
            if len(results) >= limit:
                break
        return results
