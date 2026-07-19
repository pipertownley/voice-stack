"""FastAPI application and HTTP routes for the memory service."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from log_config import get_logger, reset_trace_ids, set_trace_ids
from memory import MemoryStore, build_store
from models import AssertRequest, SaveTurnsRequest, SearchRequest
from sweep import ExtractionSweeper

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


def create_app(store: MemoryStore | None = None) -> FastAPI:
    """Factory for the FastAPI application.

    Tests pass a prebuilt ``store`` (wrapping fakes) and get no background
    sweep — extraction is triggered explicitly so tests stay deterministic.
    Production builds the real store and starts the sweep.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if store is not None:
            app.state.store = store
            app.state.sweeper = None
            yield
            return

        built = await build_store()
        app.state.store = built
        app.state.sweeper = ExtractionSweeper(built)
        app.state.sweeper.start()
        logger.info("memory service connected to neo4j")
        yield
        if app.state.sweeper:
            await app.state.sweeper.stop()
        await built.close()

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
    async def get_context(
        speaker_id: str, request: Request, relation: str = "", entity: str = ""
    ):
        context = await request.app.state.store.build_context(
            speaker_id, relation, entity
        )
        return {"context": context}

    @app.post("/speakers/{speaker_id}/assert")
    async def assert_fact(speaker_id: str, payload: AssertRequest, request: Request):
        await request.app.state.store.assert_fact(
            speaker_id, payload.relation, payload.object, payload.kind
        )
        return {"status": "ok"}

    @app.post("/speakers/{speaker_id}/extract")
    async def extract_now(speaker_id: str, request: Request):
        """Force extraction for a speaker's backlog now, ahead of the sweep.

        The real path is the background sweep; this exists so a live probe can
        see a fact form without waiting out the idle window.
        """
        n = await request.app.state.store.extract_for(speaker_id)
        return {"statements": n}

    @app.post("/speakers/{speaker_id}/confirm")
    async def confirm_speaker(speaker_id: str, request: Request):
        """Mark a speaker permanent and form the facts from their backlog.

        The pipeline calls this when naming settles who a provisional speaker is.
        Until then the sweep leaves their turns un-extracted, so a misidentified
        or never-named voice forms no facts.
        """
        formed = await request.app.state.store.confirm(speaker_id)
        return {"status": "ok", "statements": formed}

    @app.post("/speakers/{source}/merge-into/{target}")
    async def merge_speakers(source: str, target: str, request: Request):
        await request.app.state.store.merge_speakers(source, target)
        return {"status": "ok"}

    return app
