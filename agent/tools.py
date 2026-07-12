"""Tool schemas and callable mapping."""

import logging
from typing import Any

from memory import MemoryService
from pipeline import PipelineService

logger = logging.getLogger(__name__)


FACT_TOOL = {
    "type": "function",
    "function": {
        "name": "remember_fact",
        "description": (
            "Store a memory about the current speaker. Memories are stored with semantic embeddings "
            "for natural-language recall later. Content can be a string or JSON object. Use categories: "
            "identity (name, traits), preference (likes, dislikes), context (projects, status), general."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "memory key in lowercase_snake_case, e.g. user_name, favorite_food",
                },
                "content": {
                    "description": (
                        "memory content — string like 'Piper' or object like {'tone':'casual','verbosity':'short'}"
                    )
                },
                "category": {
                    "type": "string",
                    "description": "category: identity, preference, context, general",
                },
                "scope": {
                    "type": "string",
                    "description": "scope: private (default, only this agent) or shared (all agents)",
                    "enum": ["private", "shared"],
                },
            },
            "required": ["key", "content"],
        },
    },
}

RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_fact",
        "description": (
            "Search stored memories about the current speaker using a natural language query. "
            "Returns ranked results by semantic similarity. Use questions like 'what food does Piper like' "
            "or 'what projects is Piper working on'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "natural language query to search memories, e.g. 'food preferences' or 'what is their name'"
                    ),
                },
            },
            "required": ["query"],
        },
    },
}

RECALL_ALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_all_facts",
        "description": (
            "Recall ALL stored memories about the current speaker. "
            "Use when you need a full view of what you know about them."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}

RECALL_CONVERSATION_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_conversation",
        "description": (
            "Search past conversation turns with the current speaker using a natural language query. "
            "Returns ranked results by semantic similarity. Use to find past discussion topics, like "
            "'what did Piper say about robots' or 'did we talk about the project deadline'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "natural language query to search past conversations",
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

TOOLS = [FACT_TOOL, RECALL_TOOL, RECALL_ALL_TOOL, RECALL_CONVERSATION_TOOL, SET_NAME_TOOL]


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
            "remember_fact": lambda args: self.memory.remember_fact(
                args.get("key", ""),
                args.get("content", ""),
                args.get("category", "general"),
                args.get("scope", "private"),
                speaker_id,
                profile.id,
            ),
            "recall_fact": lambda args: self.memory.recall_fact(args.get("query", ""), speaker_id, profile.id),
            "recall_all_facts": lambda args: self.memory.recall_all_facts(speaker_id, profile.id),
            "recall_conversation": lambda args: self.memory.recall_conversation(args.get("query", ""), speaker_id),
            "set_speaker_name": lambda args: self.pipeline.set_speaker_name(args.get("name", ""), speaker_id),
        }
