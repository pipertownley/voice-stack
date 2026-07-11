"""Embedding service with a simple in-memory LRU cache."""

import logging
from collections import OrderedDict
from typing import Any

from clients import HttpClient

logger = logging.getLogger(__name__)


class EmbedService:
    """Talks to the Ollama embedding endpoint and caches results."""

    def __init__(
        self,
        http_client: HttpClient,
        ollama_url: str,
        embed_model: str,
        cache_size: int,
    ) -> None:
        self.http_client = http_client
        self.ollama_url = ollama_url.rstrip("/")
        self.embed_model = embed_model
        self.cache_size = cache_size
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    async def embed_text(self, text: str) -> list[float]:
        """Return embedding vector for ``text``; cache results."""
        if not text:
            return []

        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]

        logger.debug("embedding text of length %d", len(text))
        try:
            response = await self.http_client.post(
                f"{self.ollama_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()
            embedding = data.get("embedding", [])
        except Exception as exc:
            logger.warning("embedding failed: %s", exc)
            return []

        if self.cache_size > 0:
            self._cache[text] = embedding
            self._cache.move_to_end(text)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

        return embedding

    async def embed_conversation_turns(self, turns: list[dict[str, Any]]) -> None:
        """Attach an ``embedding`` key to each turn in place."""
        for turn in turns:
            text = turn.get("text", "")
            turn["embedding"] = await self.embed_text(text)
