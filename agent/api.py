"""FastAPI application and HTTP routes for the agent service."""

import asyncio
import dataclasses
import json
import logging
import time
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from clients import HttpClient
from config import (
    AGENT_TZ,
    AGENTS_CONFIG_PATH,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_VOICE,
    LLM_API_KEY,
    LLM_URL,
    MEMORY_URL,
    PIPELINE_URL,
    SESSION_TIMEOUT,
)
from llm import (
    AgentRegistry,
    ModelFactory,
    build_history,
    build_prompt,
    model_settings,
    run_turn,
    stream_turn,
)
from log_config import get_logger, reset_trace_ids, set_trace_ids
from memory import MemoryService
from models import (
    AgentResponse,
    HealthResponse,
    ProfileDetail,
    ProfileSummary,
    SegmentPayload,
)
from sessions import SessionService
from tools import RunDeps, ToolService
from tools.set_speaker_name import PipelineService

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


async def _echo_events(text: str):
    yield {"type": "delta", "text": text}
    yield {"type": "final", "text": text, "thinking": None, "tool_calls": None}


def _finalize_turn(
    session_service: SessionService,
    memory_service: MemoryService,
    payload: SegmentPayload,
    profile,
    speaker_id: str | None,
    response_text: str,
    thinking: str | None,
    tool_calls: list[dict] | None,
    now_display: str,
    now_iso: str,
) -> None:
    """Record a completed turn: speaker-merge bookkeeping, session history, memory save."""
    if tool_calls:
        for tc in tool_calls:
            if tc.get("name") == "set_speaker_name":
                meta = tc.get("meta") or {}
                canonical_id = meta.get("canonical_id")
                if meta.get("merged") and canonical_id and speaker_id and canonical_id != speaker_id:
                    session_service.reassign_speaker(
                        payload.session_id, speaker_id, canonical_id
                    )
                    logger.info(
                        "speaker merged %s -> %s, session turns reassigned",
                        speaker_id,
                        canonical_id,
                    )
                    speaker_id = canonical_id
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
                "trusted": payload.trusted,
                "created_at": now_iso,
            },
            {
                "role": "agent",
                "text": response_text,
                "trusted": payload.trusted,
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and tear down service dependencies."""
    from config import NOTES_DIR, ProfileRepository
    from tools.get_weather import WeatherService
    from tools.manage_notes import NotesService
    from tools.memory import MemoryToolService
    from tools.web import WebService

    profile_repo = ProfileRepository(
        config_path=AGENTS_CONFIG_PATH,
        default_voice=DEFAULT_VOICE,
        default_temperature=DEFAULT_TEMPERATURE,
        default_max_tokens=DEFAULT_MAX_TOKENS,
        default_model=DEFAULT_MODEL,
    )
    profile_repo.load()

    async with AsyncExitStack() as stack:
        http_client = HttpClient(timeout=30.0)
        await http_client.start()
        stack.push_async_callback(http_client.close)

        memory_service = MemoryService(
            http_client=http_client,
            memory_url=MEMORY_URL,
        )
        pipeline_service = PipelineService(
            http_client=http_client,
            pipeline_url=PIPELINE_URL,
        )
        tool_service = ToolService(
            memory_service=MemoryToolService(http_client=http_client, memory_url=MEMORY_URL),
            pipeline_service=pipeline_service,
            web_service=WebService(),
            notes_service=NotesService(NOTES_DIR),
            weather_service=WeatherService(http_client),
        )

        model_factory = ModelFactory(base_url=LLM_URL, api_key=LLM_API_KEY)
        stack.push_async_callback(model_factory.close)
        session_service = SessionService(timeout=SESSION_TIMEOUT)
        registry = AgentRegistry(profile_repo, AGENTS_CONFIG_PATH)
        await registry.start()
        stack.push_async_callback(registry.close)

        app.state.profile_repo = profile_repo
        app.state.http_client = http_client
        app.state.memory_service = memory_service
        app.state.pipeline_service = pipeline_service
        app.state.tool_service = tool_service
        app.state.model_factory = model_factory
        app.state.agent_registry = registry
        app.state.session_service = session_service

        logger.info("Agent service started with %d profiles", len(profile_repo.profiles))
        yield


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

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        return HealthResponse(text="ok")

    @app.post("/", response_model=AgentResponse)
    async def receive_segment(
        payload: SegmentPayload,
        request: Request,
        x_agent_profile: str | None = Header(default=None, alias="X-Agent-Profile"),
        x_thinking_enabled: str | None = Header(default=None, alias="X-Thinking-Enabled"),
        x_reasoning_effort: str | None = Header(default=None, alias="X-Reasoning-Effort"),
    ):
        repo = request.app.state.profile_repo
        profile = repo.get_profile(x_agent_profile)

        overrides = {}
        if x_thinking_enabled is not None:
            overrides["thinking"] = x_thinking_enabled.lower() == "true"
        if x_reasoning_effort is not None:
            overrides["reasoning_effort"] = x_reasoning_effort
        if overrides:
            profile = dataclasses.replace(profile, **overrides)
        if profile.thinking and not profile.reasoning_effort:
            profile = dataclasses.replace(profile, reasoning_effort="high")
        logger.info(
            "segment from %s (profile=%s): %s",
            payload.speaker_label or payload.speaker_id,
            profile.id,
            payload.transcript.get("text", ""),
        )

        session_service: SessionService = request.app.state.session_service
        memory_service: MemoryService = request.app.state.memory_service
        model_factory = request.app.state.model_factory
        agent = request.app.state.agent_registry.get_agent(profile.id)

        session_service.schedule_idle_cleanup(payload.session_id)

        speaker_id = payload.speaker_id or None

        now = datetime.now(AGENT_TZ)
        now_display = now.strftime("%Y-%m-%d %H:%M")
        now_iso = now.isoformat()

        model = model_factory.model_for(profile.model)
        if model is None:
            stdlib_logger.warning("LLM client not configured, echoing input")
            turn = None
        else:
            turn = dict(
                agent=agent,
                prompt=build_prompt(payload.speaker_label, payload.transcript.get("text", "")),
                deps=RunDeps(
                    tools=request.app.state.tool_service,
                    profile=profile,
                    speaker_id=speaker_id,
                    speaker_label=payload.speaker_label,
                    session_id=payload.session_id,
                    trusted=payload.trusted,
                ),
                message_history=build_history(session_service.get_history(payload.session_id)),
                model=model,
                settings=model_settings(profile),
            )

        wants_stream = profile.stream and "application/x-ndjson" in request.headers.get("accept", "")

        if wants_stream:
            async def event_stream():
                if turn is None:
                    events = _echo_events(payload.transcript.get("text", ""))
                else:
                    events = stream_turn(**turn)
                async for event in events:
                    # Finalize before yielding "final" so a client disconnect
                    # mid-stream can't skip turn recording.
                    if event.get("type") == "final":
                        _finalize_turn(
                            session_service,
                            memory_service,
                            payload,
                            profile,
                            speaker_id,
                            event.get("text", ""),
                            event.get("thinking"),
                            event.get("tool_calls"),
                            now_display,
                            now_iso,
                        )
                    yield json.dumps(event) + "\n"

            return StreamingResponse(event_stream(), media_type="application/x-ndjson")

        if turn is None:
            response_text = payload.transcript.get("text", "")
            thinking = None
            tool_calls = None
        else:
            response_text, thinking, tool_calls = await run_turn(**turn)

        _finalize_turn(
            session_service,
            memory_service,
            payload,
            profile,
            speaker_id,
            response_text,
            thinking,
            tool_calls,
            now_display,
            now_iso,
        )

        return AgentResponse(text=response_text, thinking=thinking, tool_calls=tool_calls)

    return app
