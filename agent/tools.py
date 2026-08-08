"""Tool schemas and callable mapping."""

import logging
from datetime import datetime
from typing import Any

from config import AGENT_TZ
from memory import MemoryService
from notes import NotesService
from pipeline import PipelineService
from web_tools import WebService

logger = logging.getLogger(__name__)


RECALL_TOPIC_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_topic",
        "description": (
            "Fallback episodic search: find the exact past turns where a concrete "
            "subject came up — a place, a project, a specific thing that was said. "
            "Reach for this only after recall_about_speaker, and only when you need "
            "the wording of a past exchange. The query must be a concrete subject; "
            "never search 'our conversation', 'last time', or 'what did we discuss' — "
            "a vague query returns unrelated turns, not a summary. For who the speaker "
            "is or what they're like, use recall_about_speaker."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "a concrete subject to find, e.g. 'the cabin in montana', "
                        "'the soldering project' — not 'our last chat'"
                    ),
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
            "Store the current speaker's name on their profile, so you recognize "
            "them by name from here on. Call it the first time an unknown speaker "
            "tells you their name."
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
            "Your default for recall — read the current speaker's durable facts "
            "from the knowledge graph. Ask by how the speaker relates to what you "
            "want. Pass 'relation' for a category: works_as for their job, "
            "lives_in for home, enjoys/dislikes for tastes, knows for people they "
            "know, interested_in, has. Pass 'entity' instead to look a specific "
            "thing up by name ('fishing'). Pass neither to get their whole "
            "profile — name and every stored fact. The name always comes back. "
            "For the exact wording of a specific past exchange, use recall_topic."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "relation": {
                    "type": "string",
                    "enum": [
                        "enjoys",
                        "dislikes",
                        "interested_in",
                        "knows",
                        "has",
                        "works_as",
                        "lives_in",
                    ],
                    "description": (
                        "the category to recall — works_as for 'what do I do?', "
                        "enjoys for 'what are my hobbies?', lives_in for 'where "
                        "do I live?'"
                    ),
                },
                "entity": {
                    "type": "string",
                    "description": (
                        "a specific thing to look up by name, e.g. 'fishing' — "
                        "use instead of relation when the speaker names the thing"
                    ),
                },
            },
        },
    },
}

REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember_about_speaker",
        "description": (
            "Immediately record one durable fact about the current speaker. "
            "Most facts are captured automatically from the conversation, so "
            "reach for this only when you want to be certain something lasting "
            "is saved right away — their job, where they live, what they like "
            "or dislike. One fact per call. Use set_speaker_name, not this "
            "tool, for their name."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "relation": {
                    "type": "string",
                    "enum": [
                        "enjoys",
                        "dislikes",
                        "interested_in",
                        "knows",
                        "has",
                        "works_as",
                        "lives_in",
                    ],
                    "description": "how the speaker relates to the object",
                },
                "object": {
                    "type": "string",
                    "description": (
                        "short noun phrase for the thing, e.g. 'fishing', "
                        "'plumber', 'fort collins'"
                    ),
                },
            },
            "required": ["relation", "object"],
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

FETCH_WEB_PAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_web_page",
        "description": "Fetch a public HTML page and return its readable content as Markdown.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "full public http or https URL"},
            },
            "required": ["url"],
        },
    },
}

SEARCH_WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Search the public web for current information. Returns titles, URLs, and snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "specific web search query"},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "maximum results; defaults to 5",
                },
            },
            "required": ["query"],
        },
    },
}

MANAGE_NOTES_TOOL = {
    "type": "function",
    "function": {
        "name": "manage_notes",
        "description": (
            "Manage shared Markdown notes and todo lists. Use nested paths to organize notes. "
            "List or read existing notes; create, replace, or delete a note when the user asks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "read", "create", "update", "delete"],
                },
                "path": {
                    "type": "string",
                    "description": "relative path such as todos/home.md; optional only for list",
                },
                "content": {
                    "type": "string",
                    "description": "complete Markdown content for create or update",
                },
            },
            "required": ["action"],
        },
    },
}

TOOLS = [
    SET_NAME_TOOL,
    RECALL_TOPIC_TOOL,
    RECALL_SPEAKER_TOOL,
    REMEMBER_TOOL,
    GET_TIME_TOOL,
    FETCH_WEB_PAGE_TOOL,
    SEARCH_WEB_TOOL,
    MANAGE_NOTES_TOOL,
]


class ToolService:
    """Manages tool definitions and binds them to services at call time."""

    def __init__(
        self,
        memory_service: MemoryService,
        pipeline_service: PipelineService,
        web_service: WebService,
        notes_service: NotesService,
    ) -> None:
        self.memory = memory_service
        self.pipeline = pipeline_service
        self.web = web_service
        self.notes = notes_service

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
            "recall_about_speaker": lambda args: self._recall_about_speaker(
                speaker_id, args.get("relation", ""), args.get("entity", "")
            ),
            "remember_about_speaker": lambda args: self.memory.remember(
                speaker_id,
                args.get("relation", ""),
                args.get("object", ""),
            ),
            "set_speaker_name": lambda args: self.pipeline.set_speaker_name(args.get("name", ""), speaker_id),
            "get_current_time": self._get_current_time,
            "fetch_web_page": self.web.fetch_page,
            "search_web": self.web.search,
            "manage_notes": self.notes.manage,
        }

    async def _recall_about_speaker(
        self, speaker_id: str | None, relation: str = "", entity: str = ""
    ) -> str:
        """Return stored facts about the speaker — by relation, by entity, or all.

        relation scopes to a category (works_as, enjoys, ...); entity looks a
        thing up by name; neither returns the whole typed profile. The name
        always rides along.
        """
        if not speaker_id:
            return "no speaker identified"
        context = await self.memory.get_context(speaker_id, relation, entity)
        return context or "nothing stored about this speaker yet"

    async def _get_current_time(self, args: dict[str, Any]) -> str:
        """Return the current local date and time, including the zone abbreviation."""
        return datetime.now(AGENT_TZ).strftime("%A, %Y-%m-%d %H:%M %Z")
