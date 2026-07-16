"""FastAPI application and HTTP routes for the memory service."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from log_config import get_logger, reset_trace_ids, set_trace_ids
from memory import MemoryStore
from models import SaveTurnsRequest, SearchRequest, UpsertMemoryRequest

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


def _build_memory_client():
    from neo4j import time as neo4j_time  # noqa: F401  (fail fast if driver missing)
    from neo4j_agent_memory import ExtractionConfig, MemoryClient, MemorySettings
    from neo4j_agent_memory.config.settings import MemoryConfig, Neo4jConfig
    from neo4j_agent_memory.llm import from_provider
    from pydantic import SecretStr

    import config

    embedding = from_provider(
        config.MEMORY_EMBEDDING_MODEL,
        kind="embedding",
        api_base=config.OLLAMA_URL,
        dimensions=config.MEMORY_EMBEDDING_DIMENSIONS,
    )
    llm = None
    if config.MEMORY_LLM_MODEL:
        llm = from_provider(
            config.MEMORY_LLM_MODEL,
            kind="llm",
            api_key=config.MEMORY_LLM_API_KEY or None,
        )

    settings = MemorySettings(
        neo4j=Neo4jConfig(
            uri=config.NEO4J_URI,
            username=config.NEO4J_USERNAME,
            password=SecretStr(config.NEO4J_PASSWORD),
        ),
        embedding=embedding,
        llm=llm,
        # LLM-only extraction: the default pipeline pulls spaCy + GLiNER
        # (torch) into the image; extraction quality comes from the cloud
        # model instead.
        extraction=ExtractionConfig(extractor_type="llm" if llm else "none"),
        memory=MemoryConfig(multi_tenant=True),
    )
    return MemoryClient(settings)


def create_app(store: MemoryStore | None = None) -> FastAPI:
    """Factory for the FastAPI application.

    Tests pass a prebuilt ``store`` wrapping a fake client; production
    builds the real neo4j-agent-memory client in the lifespan.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if store is not None:
            app.state.store = store
            yield
            return

        client = _build_memory_client()
        await client.connect()
        app.state.store = MemoryStore(client)
        logger.info("memory service connected to neo4j")
        yield
        await client.close()

    app = FastAPI(title="Memory Service", lifespan=lifespan)

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next):
        sid = request.headers.get("X-Session-ID", "")
        tid = request.headers.get("X-Turn-ID", "")
        tokens = set_trace_ids(sid, tid)

        logger.info("incoming request", method=request.method, path=request.url.path)
        start = time.monotonic()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = int((time.monotonic() - start) * 1000)
            stdlib_logger.exception(
                "request failed: %s %s (%dms)", request.method, request.url.path, duration_ms
            )
            reset_trace_ids(tokens)
            raise

        duration_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "incoming response",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=duration_ms,
        )
        reset_trace_ids(tokens)
        return response

    @app.get("/health")
    async def health_check(request: Request):
        await request.app.state.store.health_check()
        return {"status": "ok"}

    @app.post("/speakers/{speaker_id}/turns")
    async def save_turns(speaker_id: str, payload: SaveTurnsRequest, request: Request):
        saved = await request.app.state.store.save_turns(
            speaker_id, payload.session_id, payload.turns
        )
        return {"saved": saved}

    @app.post("/speakers/{speaker_id}/turns/search")
    async def search_turns(speaker_id: str, payload: SearchRequest, request: Request):
        return await request.app.state.store.search_turns(
            speaker_id, payload.query, payload.limit
        )

    @app.get("/speakers/{speaker_id}/context")
    async def get_context(speaker_id: str, request: Request, query: str = ""):
        context = await request.app.state.store.build_context(speaker_id, query)
        return {"context": context}

    @app.post("/speakers/{speaker_id}/memories")
    async def upsert_memory(speaker_id: str, payload: UpsertMemoryRequest, request: Request):
        await request.app.state.store.upsert_memory(
            speaker_id, payload.key, payload.content, payload.category
        )
        return {"status": "ok"}

    @app.post("/speakers/{source}/merge-into/{target}")
    async def merge_speakers(source: str, target: str, request: Request):
        await request.app.state.store.merge_speakers(source, target)
        return {"status": "ok"}

    return app
