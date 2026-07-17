"""Text embeddings via ollama's HTTP API.

Called directly rather than through any provider-abstraction library: we talk
to exactly one embedding endpoint. Observed shape, pinned in
tests/test_contract.py: POST /api/embeddings {model, prompt} returns
{"embedding": [float, ...]} of EMBEDDING_DIMENSIONS length.
"""

import httpx

import config
from log_config import get_logger

logger = get_logger(__name__)


class Embedder:
    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self._base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self._model = model or config.EMBEDDING_MODEL
        self._client = httpx.AsyncClient(timeout=30.0)

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.post(
            f"{self._base_url}/api/embeddings",
            json={"model": self._model, "prompt": text},
        )
        resp.raise_for_status()
        vector = resp.json()["embedding"]
        if len(vector) != config.EMBEDDING_DIMENSIONS:
            # The vector index is created for a fixed dimension; a mismatch
            # means the model changed under us and every write would be
            # rejected by Neo4j. Fail loudly here instead.
            raise ValueError(
                f"embedding dimension {len(vector)} != configured "
                f"{config.EMBEDDING_DIMENSIONS}"
            )
        return vector

    async def close(self) -> None:
        await self._client.aclose()
