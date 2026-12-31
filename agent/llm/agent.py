"""The agent, its model, and the settings each turn runs with."""

from collections.abc import Sequence
from datetime import datetime

import httpx2
from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, PrepareTools
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.toolsets import AbstractToolset

from config import AGENT_TZ, AgentProfile
from log_config import session_id_var, turn_id_var
from tools import TOOL_NAMES, TOOLS, RunDeps

from .history import build_instructions

TOOL_ROUND_LIMIT = 5


async def _inject_trace_headers(request) -> None:
    sid = session_id_var.get("")
    tid = turn_id_var.get("")
    if sid:
        request.headers["X-Session-ID"] = sid
    if tid:
        request.headers["X-Turn-ID"] = tid


class ModelFactory:
    """Builds one model per model name against a single OpenAI-compatible endpoint.

    The provider name is a wire protocol, not a vendor: the deployment points
    this at api.deepseek.com. An empty base_url means no LLM is configured, and
    `model_for` returns None so the caller can fall back to echoing.
    """

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self._client: httpx2.AsyncClient | None = None
        self._models: dict[str, OpenAIChatModel] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def model_for(self, model_name: str | None) -> OpenAIChatModel | None:
        if not self.is_configured or not model_name:
            return None
        if model_name not in self._models:
            if self._client is None:
                self._client = httpx2.AsyncClient(
                    timeout=120.0, event_hooks={"request": [_inject_trace_headers]}
                )
            self._models[model_name] = OpenAIChatModel(
                model_name,
                provider=OpenAIProvider(
                    base_url=self.base_url, api_key=self.api_key, http_client=self._client
                ),
            )
        return self._models[model_name]

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def model_settings(profile: AgentProfile) -> OpenAIChatModelSettings:
    """Per-turn model settings, thinking included.

    pydantic-ai's cross-provider `thinking` setting puts nothing on the wire for
    an OpenAI-compatible endpoint — probed against the live API, all of True,
    'high' and False produced an identical request body. What DeepSeek reads is
    `reasoning_effort` plus a `thinking` object in the body, so both go through
    explicitly. If a version bump makes the unified setting work, this can go;
    until then, dropping it silently turns reasoning off.
    """
    settings = OpenAIChatModelSettings()
    if profile.temperature is not None:
        settings["temperature"] = profile.temperature
    if profile.max_tokens is not None:
        settings["max_tokens"] = profile.max_tokens
    if profile.thinking:
        settings["extra_body"] = {"thinking": {"type": "enabled"}}
        if profile.reasoning_effort:
            settings["openai_reasoning_effort"] = profile.reasoning_effort
    else:
        settings["extra_body"] = {"thinking": {"type": "disabled"}}
    return settings


async def _instructions(ctx: RunContext[RunDeps]) -> str:
    today = datetime.now(AGENT_TZ).strftime("%A, %Y-%m-%d")
    return build_instructions(ctx.deps.profile, today)


async def _prepare_tools(
    ctx: RunContext[RunDeps], tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    """Offer only the tools this profile allows, and only ones worth calling.

    set_speaker_name is withdrawn once the speaker has a name — there is nothing
    to save and renaming them would be wrong. The tool itself still refuses when
    there is no speaker id, so a model that names it anyway cannot do damage.
    """
    allowed = ctx.deps.profile.allowed_tools
    allowed_names = set(allowed) if allowed is not None else None
    known_speaker = bool(ctx.deps.speaker_label and ctx.deps.speaker_label != "Unknown")
    filtered = []
    for tool in tool_defs:
        if tool.name not in TOOL_NAMES:
            filtered.append(tool)
        elif allowed_names is None or tool.name in allowed_names:
            if not (known_speaker and tool.name == "set_speaker_name"):
                filtered.append(tool)
    return filtered


def create_agent(
    capabilities: Sequence[AbstractCapability] | None = None,
    toolsets: Sequence[AbstractToolset] | None = None,
    name: str = "voice_agent",
) -> Agent[RunDeps, str]:
    return Agent(
        name=name,
        deps_type=RunDeps,
        output_type=str,
        tools=TOOLS,
        toolsets=list(toolsets or []),
        instructions=_instructions,
        capabilities=[PrepareTools(_prepare_tools), *(capabilities or [])],
    )
