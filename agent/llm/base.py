"""Abstract base class for LLM providers."""

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from config import AgentProfile, ProfileRepository
from log_config import get_logger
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

    def build_context(
        self,
        payload: Any,
        profile: AgentProfile,
        summary: str,
        undreamed_turns: str,
        history: list[dict],
        now: str = "",
    ) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": profile.prompt}]

        if summary or undreamed_turns:
            context_parts = []
            if summary:
                speaker_name = payload.speaker_label or "this person"
                context_parts.append(f"## About {speaker_name}\n{summary}")
            if undreamed_turns:
                context_parts.append(f"## Recent conversation\n{undreamed_turns}")
            messages.append({"role": "system", "content": "\n\n".join(context_parts)})

        current_speaker = payload.speaker_label or "Unknown"
        for turn in history:
            ts = turn.get("timestamp", "")
            prefix = f"[{ts}] " if ts else ""
            if turn.get("role") == "agent":
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": f"{prefix}{turn['text']}"}
                if turn.get("reasoning"):
                    assistant_msg["reasoning_content"] = turn["reasoning"]
                messages.append(assistant_msg)
            else:
                speaker = turn.get("speaker", "Unknown")
                messages.append({"role": "user", "content": f"{prefix}[{speaker}]: {turn['text']}"})

        current_prefix = f"[{now}] " if now else ""
        messages.append(
            {
                "role": "user",
                "content": f"{current_prefix}[{current_speaker}]: {payload.transcript.get('text', '')}",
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
        tool_map = self.tool_service.make_tool_map(speaker_id, profile)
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
                    result_str = await handler(tc.arguments) if handler else "unknown tool"
                    logger.info("tool call: %s(%s) -> %s", tc.name, tc.arguments, result_str)
                    tool_calls_log.append(
                        {"name": tc.name, "arguments": json.dumps(tc.arguments), "result": result_str}
                    )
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
