"""Tool schemas and callable mapping."""

import logging
from typing import Any

from memory import MemoryService
from pipeline import PipelineService

logger = logging.getLogger(__name__)


RECALL_TOPIC_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_topic",
        "description": (
            "Search past conversations with the current speaker for a specific topic. "
            "Use when the user asks about something discussed previously that isn't in "
            "your current context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "topic or question to search for",
                },
            },
            "required": ["query"],
        },
    },
}

SET_NAME_TOOL = {
    "type": "function",
    "function": {
        "name": "set_speaker_name",
        "description": (
            "Label the current speaker. This permanently stores their name and "
            "creates a user_name memory automatically."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "the speaker's name"},
            },
            "required": ["name"],
        },
    },
}

TOOLS = [SET_NAME_TOOL, RECALL_TOPIC_TOOL]


class ToolService:
    """Manages tool definitions and binds them to services at call time."""

    def __init__(
        self,
        memory_service: MemoryService,
        pipeline_service: PipelineService,
    ) -> None:
        self.memory = memory_service
        self.pipeline = pipeline_service

    def get_profile_tools(self, profile, speaker_label: str | None = None) -> list[dict[str, Any]]:
        """Return tools filtered by the profile's allowed_tools list.

        If the speaker is already known (label is not None and not 'Unknown'),
        omit set_speaker_name since it's unnecessary.
        """
        if profile.allowed_tools is None:
            tools = TOOLS
        else:
            allowed = set(profile.allowed_tools)
            tools = [t for t in TOOLS if t["function"]["name"] in allowed]

        if speaker_label and speaker_label != "Unknown":
            tools = [t for t in tools if t["function"]["name"] != "set_speaker_name"]

        return tools

    def make_tool_map(self, speaker_id: str | None, profile) -> dict[str, Any]:
        """Return a mapping from tool name to callable bound to the current speaker."""
        return {
            "recall_topic": lambda args: self.memory.recall_topic(args.get("query", ""), speaker_id),
            "set_speaker_name": lambda args: self.pipeline.set_speaker_name(args.get("name", ""), speaker_id),
        }
