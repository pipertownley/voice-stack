"""LLM provider package — clean separation of provider logic.

Usage:
    from llm import create_provider

    service = create_provider(
        provider="ollama",
        profile_repo=repo,
        tool_service=tools,
        base_url=LLM_URL,
        api_key=LLM_API_KEY,
    )
    text, thinking, tool_calls = await service.run_llm(messages, profile=profile)
"""

from config import ProfileRepository
from tools import ToolService

from .base import CompletionResult, LLMService, ToolCallInfo
from .deepseek import DeepSeekProvider
from .ollama import OllamaProvider
from .openai import OpenAIProvider

__all__ = [
    "CompletionResult",
    "DeepSeekProvider",
    "LLMService",
    "OllamaProvider",
    "OpenAIProvider",
    "ToolCallInfo",
    "create_provider",
]

_PROVIDERS: dict[str, type[LLMService]] = {
    "openai": OpenAIProvider,
    "deepseek": DeepSeekProvider,
    "ollama": OllamaProvider,
}


def create_provider(
    provider: str,
    profile_repo: ProfileRepository,
    tool_service: ToolService,
    *,
    base_url: str = "",
    api_key: str = "none",
) -> LLMService:
    """Select a provider class by name and hand in config.

    All providers accept the same LLM_URL / LLM_API_KEY values.
    """
    cls = _PROVIDERS.get(provider.lower())
    if cls is None:
        raise ValueError(f"unknown LLM provider: {provider!r} (available: {', '.join(_PROVIDERS)})")
    return cls(
        profile_repo=profile_repo,
        tool_service=tool_service,
        base_url=base_url,  # type: ignore[call-arg]
        api_key=api_key,  # type: ignore[call-arg]
    )
