"""Running one turn, in the two shapes api.py needs."""

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.run import AgentRunResultEvent
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from log_config import get_logger
from tool_results import is_tool_error
from tools import RunDeps

from .agent import TOOL_ROUND_LIMIT

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)

ERROR_TEXT = "Sorry, trouble processing."

# One request opens the turn, each tool round costs another.
USAGE_LIMITS = UsageLimits(request_limit=TOOL_ROUND_LIMIT + 1)


def _tool_call_entry(name: str, args: Any, result: str, metadata: dict | None) -> dict:
    arguments = args if isinstance(args, str) else json.dumps(args or {})
    entry = {"name": name, "arguments": arguments, "result": result}
    if metadata:
        entry["meta"] = metadata
    return entry


def _log_tool_call(name: str, arguments: str, result: str) -> None:
    if name in {"write_memory", "read_memory", "delete_memory", "search_memory"}:
        logger.info("tool call: %s -> Harness memory content redacted", name)
        return
    # A tool that failed is not routine traffic. The model may answer as though
    # it worked, so the log is the only place the failure is certain to show up.
    log = logger.warning if is_tool_error(result) else logger.info
    log("tool call: %s(%s) -> %s", name, arguments, result)


def _thinking_of(messages: list) -> str | None:
    parts = [
        p.content
        for m in messages
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ThinkingPart) and p.content
    ]
    return "".join(parts) if parts else None


async def run_turn(
    agent: Agent[RunDeps, str],
    prompt: str,
    deps: RunDeps,
    message_history: list,
    model: Model,
    settings: ModelSettings,
) -> tuple[str, str | None, list[dict] | None]:
    logger.info(
        "run_turn start",
        speaker_id=deps.speaker_id,
        profile_id=deps.profile.id,
        model=deps.profile.model,
    )
    start = time.monotonic()
    try:
        result = await agent.run(
            prompt,
            deps=deps,
            message_history=message_history,
            model=model,
            model_settings=settings,
            usage_limits=USAGE_LIMITS,
        )
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        stdlib_logger.exception("LLM failed after %dms: %s", duration_ms, e)
        return (ERROR_TEXT, None, None)

    messages = result.new_messages()
    tool_calls: list[dict] = []
    pending: dict[str, tuple[str, Any]] = {}
    for message in messages:
        for part in message.parts:
            if part.part_kind == "tool-call":
                pending[part.tool_call_id] = (part.tool_name, part.args)
            elif isinstance(part, ToolReturnPart):
                name, args = pending.pop(part.tool_call_id, (part.tool_name, None))
                entry = _tool_call_entry(name, args, str(part.content), part.metadata)
                _log_tool_call(entry["name"], entry["arguments"], entry["result"])
                tool_calls.append(entry)

    text = result.output.strip()
    thinking = _thinking_of(messages)
    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "run_turn done",
        speaker_id=deps.speaker_id,
        profile_id=deps.profile.id,
        text_length=len(text),
        has_thinking=thinking is not None,
        tool_calls_count=len(tool_calls),
        duration_ms=duration_ms,
    )
    return (text, thinking, tool_calls or None)


async def stream_turn(
    agent: Agent[RunDeps, str],
    prompt: str,
    deps: RunDeps,
    message_history: list,
    model: Model,
    settings: ModelSettings,
) -> AsyncIterator[dict]:
    """Yield NDJSON events, always terminated by exactly one "final".

    - {"type": "delta", "text": ...}       speakable text only, never thinking
    - {"type": "tool_call", "name": ..., "arguments": ..., "result": ...}
    - {"type": "final", "text": ..., "thinking": ..., "tool_calls": ...}

    Invariant: at least one delta is emitted, and final["text"] equals the
    concatenation of all emitted deltas (stripped), so spoken text matches
    recorded text.
    """
    logger.info(
        "stream_turn start",
        speaker_id=deps.speaker_id,
        profile_id=deps.profile.id,
        model=deps.profile.model,
    )
    start = time.monotonic()
    emitted: list[str] = []
    tool_calls: list[dict] = []
    pending: dict[str, tuple[str, Any]] = {}
    result = None

    try:
        async with agent.run_stream_events(
            prompt,
            deps=deps,
            message_history=message_history,
            model=model,
            model_settings=settings,
            usage_limits=USAGE_LIMITS,
        ) as events:
            async for event in events:
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                    if event.part.content:
                        emitted.append(event.part.content)
                        yield {"type": "delta", "text": event.part.content}
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                    if event.delta.content_delta:
                        emitted.append(event.delta.content_delta)
                        yield {"type": "delta", "text": event.delta.content_delta}
                elif isinstance(event, FunctionToolCallEvent):
                    if emitted:
                        # Text spoken before a tool call is already on the wire and
                        # will run into the post-tool text: "Let me check the exact
                        # time.It's currently 3:27 PM". Nothing can pull it back.
                        stdlib_logger.warning(
                            "text deltas emitted before tool call; "
                            "already-streamed text will precede post-tool text"
                        )
                    pending[event.part.tool_call_id] = (event.part.tool_name, event.part.args)
                elif isinstance(event, FunctionToolResultEvent):
                    part = event.part
                    name, args = pending.pop(event.tool_call_id, (part.tool_name, None))
                    metadata = getattr(part, "metadata", None)
                    entry = _tool_call_entry(name, args, str(part.content), metadata)
                    _log_tool_call(entry["name"], entry["arguments"], entry["result"])
                    tool_calls.append(entry)
                    yield {"type": "tool_call", **entry}
                elif isinstance(event, AgentRunResultEvent):
                    result = event.result
    except Exception as e:
        duration_ms = int((time.monotonic() - start) * 1000)
        stdlib_logger.exception("LLM stream failed after %dms: %s", duration_ms, e)
        yield {"type": "delta", "text": ERROR_TEXT}
        final_text = (" ".join(["".join(emitted), ERROR_TEXT])).strip() if emitted else ERROR_TEXT
        yield {"type": "final", "text": final_text, "thinking": None, "tool_calls": None}
        return

    text = "".join(emitted).strip()
    if not text and result is not None:
        text = result.output.strip()
        if text:
            yield {"type": "delta", "text": text}

    thinking = _thinking_of(result.new_messages()) if result is not None else None
    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "stream_turn done",
        speaker_id=deps.speaker_id,
        profile_id=deps.profile.id,
        text_length=len(text),
        has_thinking=thinking is not None,
        tool_calls_count=len(tool_calls),
        duration_ms=duration_ms,
    )
    yield {
        "type": "final",
        "text": text,
        "thinking": thinking,
        "tool_calls": tool_calls or None,
    }
