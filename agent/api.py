"""FastAPI application and HTTP routes for the agent service."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from clients import HttpClient
from config import (
    AGENTS_CONFIG_PATH,
    AI_MEMORY_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING,
    DEFAULT_VOICE,
    DREAM_INTERVAL_SECS,
    EMBED_CACHE_SIZE,
    EMBED_MODEL,
    LLM_API_KEY,
    LLM_PROVIDER,
    LLM_URL,
    OLLAMA_URL,
    PIPELINE_URL,
    REASONING_EFFORT,
    SESSION_TIMEOUT,
    TURNS_RETENTION_DAYS,
    RuntimeConfig,
)
from dreaming import DreamingService
from embed import EmbedService
from llm import LLMService, create_provider
from log_config import get_logger, reset_trace_ids, set_trace_ids
from memory import MemoryService
from models import (
    AgentResponse,
    ConfigUpdate,
    HealthResponse,
    ProfileDetail,
    ProfileSummary,
    SegmentPayload,
)
from pipeline import PipelineService
from sessions import SessionService
from tools import ToolService

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and tear down service dependencies."""
    runtime_config = RuntimeConfig(
        thinking_enabled=DEFAULT_THINKING,
        reasoning_effort=REASONING_EFFORT,
    )

    from config import ProfileRepository

    profile_repo = ProfileRepository(
        config_path=AGENTS_CONFIG_PATH,
        runtime_config=runtime_config,
        default_voice=DEFAULT_VOICE,
        default_temperature=DEFAULT_TEMPERATURE,
        default_max_tokens=DEFAULT_MAX_TOKENS,
        default_model=DEFAULT_MODEL,
    )
    profile_repo.load()

    http_client = HttpClient(timeout=30.0)
    await http_client.start()

    embed_service = EmbedService(
        http_client=http_client,
        ollama_url=OLLAMA_URL,
        embed_model=EMBED_MODEL,
        cache_size=EMBED_CACHE_SIZE,
    )
    memory_service = MemoryService(
        http_client=http_client,
        embed_service=embed_service,
        ai_memory_url=AI_MEMORY_URL,
    )
    pipeline_service = PipelineService(
        http_client=http_client,
        pipeline_url=PIPELINE_URL,
    )
    tool_service = ToolService(
        memory_service=memory_service,
        pipeline_service=pipeline_service,
    )

    llm_service = create_provider(
        provider=LLM_PROVIDER,
        profile_repo=profile_repo,
        tool_service=tool_service,
        base_url=LLM_URL,
        api_key=LLM_API_KEY,
    )
    session_service = SessionService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=profile_repo,
        timeout=SESSION_TIMEOUT,
    )
    dreaming_service = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=profile_repo,
        interval_secs=DREAM_INTERVAL_SECS,
        retention_days=TURNS_RETENTION_DAYS,
    )

    app.state.runtime_config = runtime_config
    app.state.profile_repo = profile_repo
    app.state.http_client = http_client
    app.state.embed_service = embed_service
    app.state.memory_service = memory_service
    app.state.pipeline_service = pipeline_service
    app.state.tool_service = tool_service
    app.state.llm_service = llm_service
    app.state.session_service = session_service
    app.state.dreaming_service = dreaming_service

    logger.info("Agent service started with %d profiles", len(profile_repo.profiles))
    await dreaming_service.start()
    yield
    await dreaming_service.stop()
    await http_client.close()


def create_app() -> FastAPI:
    """Factory for the FastAPI application."""
    app = FastAPI(title="Agent Service", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next):
        sid = request.headers.get("X-Session-ID", "")
        tid = request.headers.get("X-Turn-ID", "")
        tokens = set_trace_ids(sid, tid)

        body_size = request.headers.get("content-length", "0")
        logger.info(
            "incoming request",
            method=request.method,
            path=request.url.path,
            body_size=int(body_size) if body_size.isdigit() else 0,
        )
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

    @app.get("/profiles", response_model=list[ProfileSummary])
    async def list_profiles(request: Request):
        repo = request.app.state.profile_repo
        return [
            ProfileSummary(
                id=profile.id,
                name=profile.name,
                description=profile.description,
                is_default=profile.is_default,
                voice=profile.voice,
                allowed_tools=profile.allowed_tools,
                allowed_skills=profile.allowed_skills,
                allowed_mcps=profile.allowed_mcps,
            )
            for profile in repo.profiles.values()
        ]

    @app.get("/profiles/{profile_id}", response_model=ProfileDetail)
    async def get_profile_detail(profile_id: str, request: Request):
        repo = request.app.state.profile_repo
        if profile_id not in repo.profiles:
            raise HTTPException(status_code=404, detail="profile not found")
        profile = repo.profiles[profile_id]
        return ProfileDetail(
            id=profile.id,
            name=profile.name,
            description=profile.description,
            is_default=profile.is_default,
            voice=profile.voice,
            allowed_tools=profile.allowed_tools,
            allowed_skills=profile.allowed_skills,
            allowed_mcps=profile.allowed_mcps,
            prompt=profile.prompt,
            model=profile.model,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            thinking=profile.thinking,
            reasoning_effort=profile.reasoning_effort,
        )

    @app.get("/config")
    async def get_config(request: Request):
        cfg: RuntimeConfig = request.app.state.runtime_config
        return {"thinking_enabled": cfg.thinking_enabled, "reasoning_effort": cfg.reasoning_effort}

    @app.post("/config")
    async def update_config(update: ConfigUpdate, request: Request):
        cfg: RuntimeConfig = request.app.state.runtime_config
        if update.thinking_enabled is None and update.reasoning_effort is None:
            raise HTTPException(status_code=400, detail="No config values provided")
        if update.thinking_enabled is not None:
            cfg.thinking_enabled = update.thinking_enabled
        if update.reasoning_effort is not None:
            cfg.reasoning_effort = update.reasoning_effort
        logger.info("config updated: thinking=%s effort=%s", cfg.thinking_enabled, cfg.reasoning_effort)
        return {"thinking_enabled": cfg.thinking_enabled, "reasoning_effort": cfg.reasoning_effort}

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        return HealthResponse(text="ok")

    @app.post("/close")
    async def close_session(payload: SegmentPayload, request: Request):
        session_service: SessionService = request.app.state.session_service
        logger.info("closing session %s", payload.session_id)
        await session_service.summarize_and_close(payload.session_id)
        session_service.session_timers.pop(payload.session_id, None)
        return {"status": "ok"}

    @app.post("/", response_model=AgentResponse)
    async def receive_segment(
        payload: SegmentPayload,
        request: Request,
        x_agent_profile: str | None = Header(default=None, alias="X-Agent-Profile"),
    ):
        repo = request.app.state.profile_repo
        profile = repo.get_profile(x_agent_profile)
        logger.info(
            "segment from %s (profile=%s): %s",
            payload.speaker_label or payload.speaker_id,
            profile.id,
            payload.transcript.get("text", ""),
        )

        session_service: SessionService = request.app.state.session_service
        memory_service: MemoryService = request.app.state.memory_service
        llm_service: LLMService = request.app.state.llm_service

        session_service.schedule_idle_cleanup(payload.session_id)

        speaker_id = payload.speaker_id or None

        now = datetime.now(timezone.utc)
        now_display = now.strftime("%Y-%m-%d %H:%M")
        now_iso = now.isoformat()

        summary_text = ""
        undreamed_turns = ""
        if session_service.needs_summary(payload.session_id, speaker_id) and speaker_id:
            summary_data = await memory_service.get_summary(speaker_id)
            if summary_data:
                summary_text = summary_data.get("summary", "")
                dreamed_up_to = summary_data.get("dreamed_up_to")
                undreamed_turns, _ = await memory_service.get_undreamed_turns(
                    speaker_id, after=dreamed_up_to, limit=20
                )
            else:
                undreamed_turns, _ = await memory_service.get_undreamed_turns(speaker_id, limit=20)
            session_service.mark_summary_injected(payload.session_id, speaker_id)

        if llm_service.client is None:
            stdlib_logger.warning("LLM client not configured, echoing input")
            response_text = payload.transcript.get("text", "")
            thinking = None
            tool_calls = None
        else:
            history = session_service.get_history(payload.session_id)
            messages = llm_service.build_context(
                payload=payload,
                profile=profile,
                summary=summary_text,
                undreamed_turns=undreamed_turns,
                history=history,
                now=now_display,
            )
            response_text, thinking, tool_calls = await llm_service.run_llm(
                messages=messages,
                speaker_id=speaker_id,
                profile=profile,
                speaker_label=payload.speaker_label,
            )

        if tool_calls:
            for tc in tool_calls:
                if tc.get("name") == "set_speaker_name":
                    result = tc.get("result", "")
                    if "merged into " in result:
                        canonical_id = result.split("merged into ")[-1].rstrip(")")
                        if speaker_id and canonical_id != speaker_id:
                            session_service.reassign_speaker(
                                payload.session_id, speaker_id, canonical_id
                            )
                            speaker_id = canonical_id
                            logger.info(
                                "speaker merged %s -> %s, session turns reassigned",
                                payload.speaker_id,
                                canonical_id,
                            )
                            payload.speaker_id = canonical_id

        session_service.add_turn(
            payload.session_id,
            {
                "role": "user",
                "text": payload.transcript.get("text", ""),
                "speaker": payload.speaker_label or "Unknown User",
                "speaker_id": payload.speaker_id,
                "timestamp": now_display,
                "created_at": now_iso,
            },
        )
        session_service.add_turn(
            payload.session_id,
            {
                "role": "agent",
                "text": response_text,
                "reasoning": thinking,
                "timestamp": now_display,
                "created_at": now_iso,
            },
        )

        asyncio.create_task(memory_service.save_conversation_turns(
            [
                {
                    "role": "user",
                    "text": payload.transcript.get("text", ""),
                    "speaker": payload.speaker_label or "Unknown User",
                    "speaker_id": payload.speaker_id,
                    "created_at": now_iso,
                },
                {
                    "role": "agent",
                    "text": response_text,
                    "reasoning": thinking,
                    "created_at": now_iso,
                },
            ],
            agent_id=profile.id,
            session_id=payload.session_id,
        ))

        session_service.schedule_idle_cleanup(payload.session_id)

        logger.info(
            "agent response sending",
            text_length=len(response_text),
            has_thinking=thinking is not None,
            tool_calls_count=len(tool_calls) if tool_calls else 0,
        )
        if stdlib_logger.isEnabledFor(logging.DEBUG):
            stdlib_logger.debug("agent response body: %s", response_text[:2000])

        return AgentResponse(text=response_text, thinking=thinking, tool_calls=tool_calls)

    return app
