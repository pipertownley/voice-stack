"""Abstract base class for LLM providers."""

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from config import AgentProfile, ProfileRepository
from log_config import get_logger
from tool_results import ToolResult, is_tool_error
from tools import ToolService

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


@dataclass
class ToolCallInfo:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class CompletionResult:
    text: str
    thinking: str | None
    tool_calls: list[ToolCallInfo] | None
    raw_message: Any


@dataclass
class TextDelta:
    text: str


def _split_tool_result(raw: Any) -> tuple[str, dict | None]:
    """Normalize a tool handler's return into (model-facing text, bookkeeping meta).

    Handlers may return a plain string or a ToolResult. The meta rides the
    tool-call record for the agent's own use and never reaches the model.
    """
    if isinstance(raw, ToolResult):
        return raw.text, (raw.meta or None)
    return raw, None


class LLMService(ABC):
    """Base class for LLM providers.

    Subclasses implement _complete() and _make_tool_result_message().
    The shared run_llm() template method handles the tool-call loop.
    """

    def __init__(
        self,
        profile_repo: ProfileRepository,
        tool_service: ToolService,
    ) -> None:
        self.profile_repo = profile_repo
        self.tool_service = tool_service
        self.client: Any = None

    @property
    def is_configured(self) -> bool:
        return self.client is not None

    def build_messages(
        self,
        payload: Any,
        profile: AgentProfile,
        history: list[dict],
        today: str = "",
    ) -> list[dict]:
        """Assemble the message list: system prompt, history, current turn.

        Takes no memory service and injects no stored facts. The model reaches
        long-term memory only by calling recall_about_speaker. An absence is
        invisible, so it is stated here: adding a memory parameter to this
        signature would undo a deliberate design decision, not fill a gap.
        """
        # Only the date (day granularity) rides the system prompt — it changes
        # once a day so it barely touches the prompt cache. Precise time-of-day
        # is never injected: it's cache-busting, and a timestamped message
        # produces timestamped (spoken!) replies because models mirror the
        # format of the message they're replying to. The agent gets the exact
        # time on demand via the get_current_time tool instead.
        system = profile.prompt
        if today:
            system = f"Today's date is {today}.\n\n{system}"
        messages: list[dict] = [{"role": "system", "content": system}]

        current_speaker = payload.speaker_label or "Unknown"
        for turn in history:
            if turn.get("role") == "agent":
                # Never show the model its own replies with a timestamp
                # prefix — that's a template it will imitate out loud.
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn["text"]}
                if turn.get("reasoning"):
                    assistant_msg["reasoning_content"] = turn["reasoning"]
                messages.append(assistant_msg)
            else:
                ts = turn.get("timestamp", "")
                prefix = f"[{ts}] " if ts else ""
                speaker = turn.get("speaker", "Unknown")
                messages.append({"role": "user", "content": f"{prefix}[{speaker}]: {turn['text']}"})

        messages.append(
            {
                "role": "user",
                "content": f"[{current_speaker}]: {payload.transcript.get('text', '')}",
            }
        )
        return messages

    @abstractmethod
    async def _complete(
        self,
        messages: list[dict],
        model: str | None,
        tools: list[dict],
        temperature: float | None,
        max_tokens: int | None,
        thinking_enabled: bool,
        reasoning_effort: str | None,
    ) -> CompletionResult:
        ...

    @abstractmethod
    def _make_tool_result_message(self, tool_call: ToolCallInfo, result: str) -> dict:
        ...

    async def _complete_stream(
        self,
        messages: list[dict],
        model: str | None,
        tools: list[dict],
        temperature: float | None,
        max_tokens: int | None,
        thinking_enabled: bool,
        reasoning_effort: str | None,
    ) -> AsyncIterator[TextDelta | CompletionResult]:
        """Yield zero or more TextDelta, then exactly one CompletionResult (last).

        Default implementation does not stream: it yields only the final result,
        so providers without a streaming override still work with run_llm_stream.
        """
        yield await self._complete(
            messages=messages,
            model=model,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_enabled=thinking_enabled,
            reasoning_effort=reasoning_effort,
        )

    async def run_llm(
        self,
        messages: list[dict],
        speaker_id: str | None = None,
        profile: AgentProfile | None = None,
        speaker_label: str | None = None,
    ) -> tuple[str, str | None, list[dict] | None]:
        if not self.is_configured:
            stdlib_logger.warning("LLM not configured")
            return ("no LLM configured", None, None)

        profile = profile or self.profile_repo.get_profile()
        tool_map = self.tool_service.make_tool_map(speaker_id, profile, speaker_label)
        tool_calls_log: list[dict] = []
        tools = self.tool_service.get_profile_tools(profile, speaker_label=speaker_label)

        logger.info(
            "run_llm start",
            speaker_id=speaker_id,
            profile_id=profile.id,
            model=profile.model,
        )
        start = time.monotonic()

        try:
            result = await self._complete(
                messages=messages,
                model=profile.model,
                tools=tools,
                temperature=profile.temperature,
                max_tokens=profile.max_tokens,
                thinking_enabled=bool(profile.thinking),
                reasoning_effort=profile.reasoning_effort,
            )

            loop_count = 0
            while result.tool_calls and loop_count < 5:
                loop_count += 1
                messages.append(result.raw_message)
                for tc in result.tool_calls:
                    handler = tool_map.get(tc.name)
                    raw = await handler(tc.arguments) if handler else "unknown tool"
                    result_str, meta = _split_tool_result(raw)
                    # A tool that failed is not routine traffic. The model may
                    # answer as though it worked, so the log is the only place
                    # the failure is certain to show up.
                    log = logger.warning if is_tool_error(result_str) else logger.info
                    log("tool call: %s(%s) -> %s", tc.name, tc.arguments, result_str)
                    entry = {"name": tc.name, "arguments": json.dumps(tc.arguments), "result": result_str}
                    if meta:
                        entry["meta"] = meta
                    tool_calls_log.append(entry)
                    messages.append(self._make_tool_result_message(tc, result_str))

                result = await self._complete(
                    messages=messages,
                    model=profile.model,
                    tools=tools,
                    temperature=profile.temperature,
                    max_tokens=profile.max_tokens,
                    thinking_enabled=bool(profile.thinking),
                    reasoning_effort=profile.reasoning_effort,
                )

            messages.append(result.raw_message)

            duration_ms = int((time.monotonic() - start) * 1000)
            logger.info(
                "run_llm done",
                speaker_id=speaker_id,
                profile_id=profile.id,
                text_length=len(result.text.strip()),
                has_thinking=result.thinking is not None,
                tool_calls_count=len(tool_calls_log) if tool_calls_log else 0,
                duration_ms=duration_ms,
            )
            return (result.text.strip(), result.thinking, tool_calls_log if tool_calls_log else None)
        except Exception as e:
            duration_ms = int((time.monotonic() - start) * 1000)
            stdlib_logger.exception("LLM failed after %dms: %s", duration_ms, e)
            return ("Sorry, trouble processing.", None, None)

    async def run_llm_stream(
        self,
        messages: list[dict],
        speaker_id: str | None = None,
        profile: AgentProfile | None = None,
        speaker_label: str | None = None,
    ) -> AsyncIterator[dict]:
        """Streaming variant of run_llm.

        Yields event dicts, always terminated by exactly one "final":
        - {"type": "delta", "text": ...}       speakable text only, never thinking
        - {"type": "tool_call", "name": ..., "arguments": ..., "result": ...}
        - {"type": "final", "text": ..., "thinking": ..., "tool_calls": ...}

        Invariant: at least one delta is emitted, and final["text"] equals the
        concatenation of all emitted deltas (stripped), so spoken text matches
        recorded text.
        """
        if not self.is_configured:
            stdlib_logger.warning("LLM not configured")
            yield {"type": "delta", "text": "no LLM configured"}
            yield {"type": "final", "text": "no LLM configured", "thinking": None, "tool_calls": None}
            return

        profile = profile or self.profile_repo.get_profile()
        tool_map = self.tool_service.make_tool_map(speaker_id, profile, speaker_label)
        tool_calls_log: list[dict] = []
        tools = self.tool_service.get_profile_tools(profile, speaker_label=speaker_label)

        logger.info(
            "run_llm_stream start",
            speaker_id=speaker_id,
            profile_id=profile.id,
            model=profile.model,
        )
        start = time.monotonic()
        emitted: list[str] = []

        try:
            loop_count = 0
            while True:
                result: CompletionResult | None = None
                async for item in self._complete_stream(
                    messages=messages,
                    model=profile.model,
                    tools=tools,
                    temperature=profile.temperature,
                    max_tokens=profile.max_tokens,
                    thinking_enabled=bool(profile.thinking),
                    reasoning_effort=profile.reasoning_effort,
                ):
                    if isinstance(item, TextDelta):
                        if item.text:
                            emitted.append(item.text)
                            yield {"type": "delta", "text": item.text}
                    else:
                        result = item
                if result is None:
                    raise RuntimeError("_complete_stream ended without a CompletionResult")

                if not result.tool_calls or loop_count >= 5:
                    break
                loop_count += 1
                if emitted:
                    stdlib_logger.warning(
                        "text deltas emitted before tool call; already-streamed text will precede post-tool text"
                    )
                messages.append(result.raw_message)
                for tc in result.tool_calls:
                    handler = tool_map.get(tc.name)
                    raw = await handler(tc.arguments) if handler else "unknown tool"
                    result_str, meta = _split_tool_result(raw)
                    # A tool that failed is not routine traffic. The model may
                    # answer as though it worked, so the log is the only place
                    # the failure is certain to show up.
                    log = logger.warning if is_tool_error(result_str) else logger.info
                    log("tool call: %s(%s) -> %s", tc.name, tc.arguments, result_str)
                    entry = {"name": tc.name, "arguments": json.dumps(tc.arguments), "result": result_str}
                    if meta:
                        entry["meta"] = meta
                    tool_calls_log.append(entry)
                    messages.append(self._make_tool_result_message(tc, result_str))
                    yield {"type": "tool_call", **entry}

            messages.append(result.raw_message)

            text = "".join(emitted).strip()
            if not text:
                text = result.text.strip()
                if text:
                    yield {"type": "delta", "text": text}

            duration_ms = int((time.monotonic() - start) * 1000)
            logger.info(
                "run_llm_stream done",
                speaker_id=speaker_id,
                profile_id=profile.id,
                text_length=len(text),
                has_thinking=result.thinking is not None,
                tool_calls_count=len(tool_calls_log) if tool_calls_log else 0,
                duration_ms=duration_ms,
            )
            yield {
                "type": "final",
                "text": text,
                "thinking": result.thinking,
                "tool_calls": tool_calls_log if tool_calls_log else None,
            }
        except Exception as e:
            duration_ms = int((time.monotonic() - start) * 1000)
            stdlib_logger.exception("LLM stream failed after %dms: %s", duration_ms, e)
            err_text = "Sorry, trouble processing."
            yield {"type": "delta", "text": err_text}
            final_text = ("".join(emitted) + " " + err_text).strip() if emitted else err_text
            yield {"type": "final", "text": final_text, "thinking": None, "tool_calls": None}
