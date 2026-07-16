"""Tool schemas and callable mapping."""

import logging
from datetime import datetime
from typing import Any

from config import AGENT_TZ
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

RECALL_SPEAKER_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_about_speaker",
        "description": (
            "Recall durable facts and preferences already stored about the current "
            "speaker (habits, likes/dislikes, ongoing projects). Use when you need "
            "to know something lasting about who you're talking to. For a specific "
            "past conversation, use recall_topic instead."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}

REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember_about_speaker",
        "description": (
            "Store one durable fact or preference about the current speaker so "
            "you can recall it in future conversations. Call this whenever they "
            "tell you something lasting about themselves — their job, where they "
            "live, what they like or dislike, an ongoing project. Nothing you are "
            "told is saved unless you call this; saying you'll remember something "
            "without calling it loses it. Store one thing per call. Use "
            "set_speaker_name, not this tool, for their name."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": (
                        "short snake_case label. For a fact, the predicate "
                        "(works_as, lives_in). For a preference, the category "
                        "(hobbies, food)."
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "the value to remember, e.g. 'senior site reliability engineer'",
                },
                "category": {
                    "type": "string",
                    "enum": ["fact", "preference"],
                    "description": (
                        "'preference' for likes, dislikes and tastes; 'fact' for "
                        "everything else."
                    ),
                },
            },
            "required": ["key", "content", "category"],
        },
    },
}

GET_TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": (
            "Get the current local date and time. Use when you need the precise "
            "time of day (the system prompt only carries the date)."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}

TOOLS = [SET_NAME_TOOL, RECALL_TOPIC_TOOL, RECALL_SPEAKER_TOOL, REMEMBER_TOOL, GET_TIME_TOOL]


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

    def make_tool_map(
        self, speaker_id: str | None, profile, speaker_label: str | None = None
    ) -> dict[str, Any]:
        """Callables for exactly the tools the model was offered — no more.

        The map must never be a superset of the advertised schemas. A model
        that names a withdrawn tool anyway would otherwise still execute it,
        which makes allowed_tools and the set_speaker_name filter advisory
        rather than enforced. Anything omitted here answers "unknown tool".
        """
        bound = self._all_callables(speaker_id)
        if profile is None:
            return bound
        offered = {
            t["function"]["name"] for t in self.get_profile_tools(profile, speaker_label)
        }
        return {name: fn for name, fn in bound.items() if name in offered}

    def _all_callables(self, speaker_id: str | None) -> dict[str, Any]:
        return {
            "recall_topic": lambda args: self.memory.recall_topic(args.get("query", ""), speaker_id),
            "recall_about_speaker": lambda args: self._recall_about_speaker(speaker_id),
            "remember_about_speaker": lambda args: self.memory.remember(
                speaker_id,
                args.get("key", ""),
                args.get("content", ""),
                args.get("category", "fact"),
            ),
            "set_speaker_name": lambda args: self.pipeline.set_speaker_name(args.get("name", ""), speaker_id),
            "get_current_time": self._get_current_time,
        }

    async def _recall_about_speaker(self, speaker_id: str | None) -> str:
        """Return stored facts and preferences about the current speaker."""
        if not speaker_id:
            return "no speaker identified"
        context = await self.memory.get_context(speaker_id)
        return context or "nothing stored about this speaker yet"

    async def _get_current_time(self, args: dict[str, Any]) -> str:
        """Return the current local date and time, including the zone abbreviation."""
        return datetime.now(AGENT_TZ).strftime("%A, %Y-%m-%d %H:%M %Z")
