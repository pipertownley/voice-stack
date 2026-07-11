import httpx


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

    async def post(self, *args, **kwargs):
        return await self.client.post(*args, **kwargs)

    async def get(self, *args, **kwargs):
        return await self.client.get(*args, **kwargs)
