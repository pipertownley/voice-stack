"""OpenAI-compatible LLM provider."""

import json
from typing import Any

from openai import AsyncOpenAI

from config import ProfileRepository
from tools import ToolService

from .base import CompletionResult, LLMService, TextDelta, ToolCallInfo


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
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else "none",
            stream=True,
        )
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(self._reasoning_kwargs(thinking_enabled, reasoning_effort))

        assert self.client is not None
        stream = await self.client.chat.completions.create(**kwargs)

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        # tool-call fragments arrive keyed by index, with arguments split across chunks
        tc_acc: dict[int, dict[str, str]] = {}
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta is None:
                continue
            if delta.content:
                text_parts.append(delta.content)
                yield TextDelta(delta.content)
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                thinking_parts.append(reasoning)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    acc = tc_acc.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        acc["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            acc["name"] = tc.function.name
                        if tc.function.arguments:
                            acc["arguments"] += tc.function.arguments

        full_text = "".join(text_parts)
        thinking = "".join(thinking_parts) if thinking_parts and thinking_enabled else None

        tool_calls: list[ToolCallInfo] | None = None
        raw_tool_calls: list[dict[str, Any]] | None = None
        if tc_acc:
            tool_calls = []
            raw_tool_calls = []
            for index in sorted(tc_acc):
                acc = tc_acc[index]
                try:
                    args = json.loads(acc["arguments"]) if acc["arguments"] else {}
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(ToolCallInfo(id=acc["id"], name=acc["name"], arguments=args))
                raw_tool_calls.append(
                    {
                        "id": acc["id"],
                        "type": "function",
                        "function": {"name": acc["name"], "arguments": acc["arguments"]},
                    }
                )

        raw_message: dict[str, Any] = {"role": "assistant", "content": full_text or None}
        if raw_tool_calls:
            raw_message["tool_calls"] = raw_tool_calls

        yield CompletionResult(
            text=full_text,
            thinking=thinking,
            tool_calls=tool_calls,
            raw_message=raw_message,
        )

    def _make_tool_result_message(self, tool_call: ToolCallInfo, result: str) -> dict:
        return {"role": "tool", "tool_call_id": tool_call.id, "content": result}
