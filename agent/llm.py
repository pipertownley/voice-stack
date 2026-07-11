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
    ) -> None:
        self.client = client
        self.profile_repo = profile_repo
        self.tool_service = tool_service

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

    @staticmethod
    def _is_reasoning_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "think" in msg or "reasoning" in msg or "reasoning_effort" in msg

    async def _create_completion(self, kwargs: dict[str, Any]) -> Any:
        try:
            return await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 400 and self._is_reasoning_error(exc):
                logger.warning("Retrying LLM without reasoning parameters: %s", exc)
                retry_kwargs = {
                    k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "extra_body")
                }
                return await self.client.chat.completions.create(**retry_kwargs)
            raise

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
        if profile.thinking:
            kwargs["reasoning_effort"] = profile.reasoning_effort
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        else:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            resp = await self._create_completion(kwargs)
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

                resp = await self._create_completion(kwargs)
                msg = resp.choices[0].message

            messages.append(msg)

            thinking = (getattr(msg, "reasoning_content", None) or None) if profile.thinking else None
            text = msg.content or ""
            return (text.strip(), thinking, tool_calls_log if tool_calls_log else None)
        except Exception as e:
            logger.error("LLM failed: %s", e)
            return ("Sorry, trouble processing.", None, None)
