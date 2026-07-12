import logging
import time

import httpx

from log_config import get_logger, session_id_var, turn_id_var

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


class HttpClient:
    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("http client not initialized")
        return self._client

    def _trace_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        sid = session_id_var.get("")
        tid = turn_id_var.get("")
        if sid:
            headers["X-Session-ID"] = sid
        if tid:
            headers["X-Turn-ID"] = tid
        return headers

    async def post(self, url, *args, **kwargs):
        trace_headers = self._trace_headers()
        if trace_headers:
            kwargs.setdefault("headers", {}).update(trace_headers)

        body_size = kwargs.get("json") and len(str(kwargs["json"])) or 0
        logger.info("outgoing request", method="POST", url=str(url), body_size=body_size)
        start = time.monotonic()

        try:
            response = await self.client.post(url, *args, **kwargs)
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.info(
                "outgoing response",
                method="POST",
                url=str(url),
                status=response.status_code,
                duration_ms=duration_ms,
                body_size=len(response.content) if hasattr(response, "content") else 0,
            )
            if stdlib_logger.isEnabledFor(logging.DEBUG):
                stdlib_logger.debug(
                    "outgoing payload: %s -> %s",
                    kwargs.get("json"),
                    response.text[:2000] if hasattr(response, "text") else None,
                )
            return response
        except Exception:
            duration_ms = int((time.monotonic() - start) * 1000)
            stdlib_logger.exception("outgoing request failed: %s (%dms)", url, duration_ms)
            raise

    async def get(self, url, *args, **kwargs):
        trace_headers = self._trace_headers()
        if trace_headers:
            kwargs.setdefault("headers", {}).update(trace_headers)

        logger.info("outgoing request", method="GET", url=str(url))
        start = time.monotonic()

        try:
            response = await self.client.get(url, *args, **kwargs)
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.info(
                "outgoing response",
                method="GET",
                url=str(url),
                status=response.status_code,
                duration_ms=duration_ms,
                body_size=len(response.content) if hasattr(response, "content") else 0,
            )
            return response
        except Exception:
            duration_ms = int((time.monotonic() - start) * 1000)
            stdlib_logger.exception("outgoing request failed: %s (%dms)", url, duration_ms)
            raise

    async def put(self, url, *args, **kwargs):
        trace_headers = self._trace_headers()
        if trace_headers:
            kwargs.setdefault("headers", {}).update(trace_headers)

        body_size = kwargs.get("json") and len(str(kwargs["json"])) or 0
        logger.info("outgoing request", method="PUT", url=str(url), body_size=body_size)
        start = time.monotonic()

        try:
            response = await self.client.put(url, *args, **kwargs)
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.info(
                "outgoing response",
                method="PUT",
                url=str(url),
                status=response.status_code,
                duration_ms=duration_ms,
                body_size=len(response.content) if hasattr(response, "content") else 0,
            )
            return response
        except Exception:
            duration_ms = int((time.monotonic() - start) * 1000)
            stdlib_logger.exception("outgoing request failed: %s (%dms)", url, duration_ms)
            raise
