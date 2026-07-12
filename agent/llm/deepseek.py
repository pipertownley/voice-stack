"""DeepSeek LLM provider — OpenAI-compatible with context management quirks.

Per DeepSeek API docs (https://api-docs.deepseek.com):

1. Stateless API — all messages must be concatenated manually (same as OpenAI).
2. Context caching is automatic (disk-based) for repetitive prefixes — no code needed.
3. reasoning_content rules in multi-turn:
   - If NO tool call between two user messages: reasoning_content is IGNORED by the API.
   - If a tool call WAS performed: reasoning_content MUST be included in all subsequent
     requests for that turn. Omitting it causes a 400 error.
   - The base run_llm() loop handles this correctly by appending the raw message object
     (which includes reasoning_content) back to the messages list.
"""

from config import ProfileRepository
from tools import ToolService

from .openai import OpenAIProvider


class DeepSeekProvider(OpenAIProvider):
    """DeepSeek provider — OpenAI-compatible API with automatic context caching."""

    DEFAULT_BASE_URL = "https://api.deepseek.com"

    def __init__(
        self,
        profile_repo: ProfileRepository,
        tool_service: ToolService,
        base_url: str = "",
        api_key: str = "none",
    ) -> None:
        if not base_url:
            base_url = self.DEFAULT_BASE_URL
        super().__init__(profile_repo, tool_service, base_url=base_url, api_key=api_key)
