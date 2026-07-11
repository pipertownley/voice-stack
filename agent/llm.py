import json
import logging
from datetime import datetime
from typing import Any

from openai import AsyncOpenAI

from config import AgentProfile, ProfileRepository
from tools import ToolService

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(
        self,
        client: AsyncOpenAI | None,
        profile_repo: ProfileRepository,
        tool_service: ToolService,
        provider: str = "openai",
    ) -> None:
        self.client = client
        self.profile_repo = profile_repo
        self.tool_service = tool_service
        self.provider = provider.lower()

    def build_prompt(
        self,
        payload: Any,
        profile: AgentProfile,
        previous: str,
        history: list[dict],
    ) -> list[dict]:
        system_content = profile.prompt
        if previous:
            system_content += f"\n\n## Previous conversation\n{previous}"

        messages: list[dict] = [{"role": "system", "content": system_content}]

        current_speaker = payload.speaker_label or "Unknown"
        for turn in history:
            if turn.get("role") == "agent":
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn["text"]}
                if turn.get("reasoning"):
                    assistant_msg["reasoning_content"] = turn["reasoning"]
                messages.append(assistant_msg)
            else:
                speaker = turn.get("speaker", "Unknown")
                messages.append({"role": "user", "content": f"[{speaker}]: {turn['text']}"})

        date_line = f"{datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        messages.append(
            {
                "role": "user",
                "content": f"{date_line}[{current_speaker}]: {payload.transcript.get('text', '')}",
            }
        )
        return messages

    def _reasoning_kwargs(self, profile: AgentProfile) -> dict[str, Any]:
        thinking_enabled = bool(profile.thinking)
        if self.provider == "ollama":
            if thinking_enabled:
                return {}
            return {"reasoning_effort": "none"}
        if thinking_enabled:
            return {
                "reasoning_effort": profile.reasoning_effort,
                "extra_body": {"thinking": {"type": "enabled"}},
            }
        return {"extra_body": {"thinking": {"type": "disabled"}}}

    @staticmethod
    def _extract_thinking(msg: Any, thinking_enabled: bool | None) -> str | None:
        if not thinking_enabled:
            return None
        return (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or getattr(msg, "thinking", None)
        )

    async def run_llm(
        self,
        messages: list[dict],
        speaker_id: str | None = None,
        profile: AgentProfile | None = None,
    ) -> tuple[str, str | None, list[dict] | None]:
        if not self.client:
            return ("no LLM configured", None, None)

        profile = profile or self.profile_repo.get_profile()
        tool_map = self.tool_service.make_tool_map(speaker_id, profile)
        tool_calls_log: list[dict] = []
        tools = self.tool_service.get_profile_tools(profile)

        kwargs: dict[str, Any] = dict(
            model=profile.model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else "none",
        )
        if profile.temperature is not None:
            kwargs["temperature"] = profile.temperature
        if profile.max_tokens is not None:
            kwargs["max_tokens"] = profile.max_tokens
        kwargs.update(self._reasoning_kwargs(profile))

        try:
            resp = await self.client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message

            loop_count = 0
            while msg.tool_calls and loop_count < 5:
                loop_count += 1
                messages.append(msg)
                for tc in msg.tool_calls:
                    fn = tc.function
                    try:
                        args = json.loads(fn.arguments)
                    except json.JSONDecodeError:
                        args = {}
                    handler = tool_map.get(fn.name)
                    result = await handler(args) if handler else "unknown tool"
                    logger.info("tool call: %s(%s) -> %s", fn.name, fn.arguments, result)
                    tool_calls_log.append({"name": fn.name, "arguments": fn.arguments, "result": result})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

                resp = await self.client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message

            messages.append(msg)

            thinking = self._extract_thinking(msg, profile.thinking)
            text = msg.content or ""
            return (text.strip(), thinking, tool_calls_log if tool_calls_log else None)
        except Exception as e:
            logger.exception("LLM failed: %s", e)
            return ("Sorry, trouble processing.", None, None)
