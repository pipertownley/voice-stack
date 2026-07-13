"""Ollama LLM provider using the native ollama Python client."""

import logging
import time
from typing import Any

from ollama import AsyncClient

from config import ProfileRepository
from log_config import get_logger, session_id_var, turn_id_var
from tools import ToolService

from .base import CompletionResult, LLMService, TextDelta, ToolCallInfo

logger = get_logger(__name__)
stdlib_logger = logging.getLogger(__name__)


async def _inject_trace_headers(request):
    sid = session_id_var.get("")
    tid = turn_id_var.get("")
    if sid:
        request.headers["X-Session-ID"] = sid
    if tid:
        request.headers["X-Turn-ID"] = tid


class OllamaProvider(LLMService):
    """Provider for Ollama using the native ollama Python client.

    Key differences from OpenAI-compatible providers:
    - Uses ollama.AsyncClient.chat() instead of openai client
    - Reasoning via 'think' param (True/False or 'low'/'medium'/'high')
    - Temperature/max_tokens go in options dict
    - Tool call arguments are already dicts (not JSON strings)
    - Tool result messages use 'tool_name' instead of 'tool_call_id'
    - No tool_choice parameter
    """

    def __init__(
        self,
        profile_repo: ProfileRepository,
        tool_service: ToolService,
        base_url: str = "",
        api_key: str = "none",
    ) -> None:
        super().__init__(profile_repo, tool_service)
        host = self._normalize_host(base_url) if base_url else ""
        self.client: Any = (
            AsyncClient(host=host, event_hooks={"request": [_inject_trace_headers]})
            if host
            else None
        )

    @staticmethod
    def _normalize_host(url: str) -> str:
        """Strip trailing /v1 (and slashes) so the ollama client gets the native base URL."""
        url = url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        return url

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
        kwargs: dict[str, Any] = dict(
            model=model or "",
            messages=messages,
        )
        if tools:
            kwargs["tools"] = tools

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            kwargs["options"] = options

        if thinking_enabled:
            kwargs["think"] = reasoning_effort or True
        else:
            kwargs["think"] = False

        logger.info(
            "llm request",
            model=model or "",
            message_count=len(messages),
            tools_count=len(tools) if tools else 0,
            thinking_enabled=thinking_enabled,
        )
        if stdlib_logger.isEnabledFor(logging.DEBUG):
            stdlib_logger.debug("llm request messages: %s", messages)

        assert self.client is not None
        start = time.monotonic()
        resp = await self.client.chat(**kwargs)
        duration_ms = int((time.monotonic() - start) * 1000)

        msg = resp.message

        tool_calls: list[ToolCallInfo] | None = None
        if msg.tool_calls:
            tool_calls = []
            for tc in msg.tool_calls:
                args = tc.function.arguments
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(
                    ToolCallInfo(id="", name=tc.function.name, arguments=args)
                )

        thinking = getattr(msg, "thinking", None) if thinking_enabled else None

        logger.info(
            "llm response",
            model=model or "",
            response_text_length=len(msg.content or ""),
            has_thinking=thinking is not None,
            tool_calls_count=len(tool_calls) if tool_calls else 0,
            duration_ms=duration_ms,
        )
        if stdlib_logger.isEnabledFor(logging.DEBUG):
            stdlib_logger.debug("llm response text: %s", (msg.content or "")[:2000])

        return CompletionResult(
            text=msg.content or "",
            thinking=thinking,
            tool_calls=tool_calls,
            raw_message=msg,
        )

    async def _complete_stream(
        self,
        messages: list[dict],
        model: str | None,
        tools: list[dict],
        temperature: float | None,
        max_tokens: int | None,
        thinking_enabled: bool,
        reasoning_effort: str | None,
    ):
        kwargs: dict[str, Any] = dict(
            model=model or "",
            messages=messages,
            stream=True,
        )
        if tools:
            kwargs["tools"] = tools

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            kwargs["options"] = options

        if thinking_enabled:
            kwargs["think"] = reasoning_effort or True
        else:
            kwargs["think"] = False

        logger.info(
            "llm stream request",
            model=model or "",
            message_count=len(messages),
            tools_count=len(tools) if tools else 0,
            thinking_enabled=thinking_enabled,
        )
        if stdlib_logger.isEnabledFor(logging.DEBUG):
            stdlib_logger.debug("llm request messages: %s", messages)

        assert self.client is not None
        start = time.monotonic()

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        raw_tool_calls: list[Any] = []
        async for part in await self.client.chat(**kwargs):
            msg = part.message
            if msg.content:
                text_parts.append(msg.content)
                yield TextDelta(msg.content)
            chunk_thinking = getattr(msg, "thinking", None)
            if chunk_thinking:
                thinking_parts.append(chunk_thinking)
            if msg.tool_calls:
                raw_tool_calls.extend(msg.tool_calls)

        duration_ms = int((time.monotonic() - start) * 1000)
        full_text = "".join(text_parts)
        thinking = "".join(thinking_parts) if thinking_parts and thinking_enabled else None

        tool_calls: list[ToolCallInfo] | None = None
        if raw_tool_calls:
            tool_calls = []
            for tc in raw_tool_calls:
                args = tc.function.arguments
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(
                    ToolCallInfo(id="", name=tc.function.name, arguments=args)
                )

        # Stream chunks never carry the assembled message, so rebuild it for the tool loop.
        raw_message: dict[str, Any] = {"role": "assistant", "content": full_text}
        if thinking_parts:
            raw_message["thinking"] = "".join(thinking_parts)
        if raw_tool_calls:
            raw_message["tool_calls"] = raw_tool_calls

        logger.info(
            "llm stream response",
            model=model or "",
            response_text_length=len(full_text),
            has_thinking=thinking is not None,
            tool_calls_count=len(tool_calls) if tool_calls else 0,
            duration_ms=duration_ms,
        )
        if stdlib_logger.isEnabledFor(logging.DEBUG):
            stdlib_logger.debug("llm response text: %s", full_text[:2000])

        yield CompletionResult(
            text=full_text,
            thinking=thinking,
            tool_calls=tool_calls,
            raw_message=raw_message,
        )

    def _make_tool_result_message(self, tool_call: ToolCallInfo, result: str) -> dict:
        return {"role": "tool", "content": result, "tool_name": tool_call.name}
