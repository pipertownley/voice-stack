"""OpenAI-compatible LLM provider."""

import json
from typing import Any

from openai import AsyncOpenAI

from config import ProfileRepository
from tools import ToolService

from .base import CompletionResult, LLMService, ToolCallInfo


class OpenAIProvider(LLMService):
    """Provider for any OpenAI-compatible API endpoint."""

    def __init__(
        self,
        profile_repo: ProfileRepository,
        tool_service: ToolService,
        base_url: str = "",
        api_key: str = "none",
    ) -> None:
        super().__init__(profile_repo, tool_service)
        self.client: AsyncOpenAI | None = (
            AsyncOpenAI(base_url=base_url, api_key=api_key) if base_url else None
        )

    def _reasoning_kwargs(self, thinking_enabled: bool, reasoning_effort: str | None) -> dict[str, Any]:
        if thinking_enabled:
            return {
                "reasoning_effort": reasoning_effort,
                "extra_body": {"thinking": {"type": "enabled"}},
            }
        return {"extra_body": {"thinking": {"type": "disabled"}}}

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
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else "none",
        )
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(self._reasoning_kwargs(thinking_enabled, reasoning_effort))

        assert self.client is not None
        resp = await self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message

        tool_calls: list[ToolCallInfo] | None = None
        if msg.tool_calls:
            tool_calls = []
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(ToolCallInfo(id=tc.id, name=tc.function.name, arguments=args))

        thinking = getattr(msg, "reasoning_content", None) if thinking_enabled else None

        return CompletionResult(
            text=msg.content or "",
            thinking=thinking,
            tool_calls=tool_calls,
            raw_message=msg,
        )

    def _make_tool_result_message(self, tool_call: ToolCallInfo, result: str) -> dict:
        return {"role": "tool", "tool_call_id": tool_call.id, "content": result}
