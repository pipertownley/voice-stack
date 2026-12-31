"""The tools the model is offered, and what it takes to call one.

Every docstring here is wire format, not documentation: pydantic-ai sends the
whole docstring as the tool description and the `Args:` entries as parameter
descriptions. The wording was tuned against a live model — the warning against
vague recall_topic queries, the relation-vs-entity split, the note that naming
belongs to set_speaker_name. Edit it the way you would edit a prompt.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic_ai import RunContext, ToolReturn

from config import AGENT_TZ, AgentProfile
from memory import MemoryService
from notes import NotesService
from pipeline import PipelineService
from tool_results import ToolResult
from web_tools import WebService

logger = logging.getLogger(__name__)

Relation = Literal[
    "enjoys",
    "dislikes",
    "interested_in",
    "knows",
    "has",
    "works_as",
    "lives_in",
]

NoteAction = Literal["list", "read", "create", "update", "delete"]


class ToolService:
    """The services the tools call, bundled so a turn carries one object."""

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


@dataclass
class RunDeps:
    """Everything a tool needs that varies per turn."""

    tools: ToolService
    profile: AgentProfile
    speaker_id: str | None = None
    speaker_label: str | None = None
    session_id: str = ""
    trusted: bool = True


async def set_speaker_name(ctx: RunContext[RunDeps], name: str) -> ToolReturn | str:
    """Store the current speaker's name on their profile, so you recognize
    them by name from here on. Call it the first time an unknown speaker
    tells you their name.

    Args:
        name: the speaker's name
    """
    result = await ctx.deps.tools.pipeline.set_speaker_name(name, ctx.deps.speaker_id)
    if isinstance(result, ToolResult):
        # meta carries the canonical id after a merge. It is bookkeeping for the
        # agent, so it rides ToolReturn.metadata and never reaches the model.
        return ToolReturn(return_value=result.text, metadata=result.meta or None)
    return result


async def recall_topic(ctx: RunContext[RunDeps], query: str) -> str:
    """Fallback episodic search: find the exact past turns where a concrete
    subject came up — a place, a project, a specific thing that was said.
    Reach for this only after recall_about_speaker, and only when you need
    the wording of a past exchange. The query must be a concrete subject;
    never search 'our conversation', 'last time', or 'what did we discuss' —
    a vague query returns unrelated turns, not a summary. For who the speaker
    is or what they're like, use recall_about_speaker.

    Args:
        query: a concrete subject to find, e.g. 'the cabin in montana', 'the
            soldering project' — not 'our last chat'
    """
    return await ctx.deps.tools.memory.recall_topic(query, ctx.deps.speaker_id)


async def recall_about_speaker(
    ctx: RunContext[RunDeps],
    relation: Relation | None = None,
    entity: str | None = None,
) -> str:
    """Your default for recall — read the current speaker's durable facts
    from the knowledge graph. Ask by how the speaker relates to what you
    want. Pass 'relation' for a category: works_as for their job,
    lives_in for home, enjoys/dislikes for tastes, knows for people they
    know, interested_in, has. Pass 'entity' instead to look a specific
    thing up by name ('fishing'). Pass neither to get their whole
    profile — name and every stored fact. The name always comes back.
    For the exact wording of a specific past exchange, use recall_topic.

    Args:
        relation: the category to recall — works_as for 'what do I do?',
            enjoys for 'what are my hobbies?', lives_in for 'where do I live?'
        entity: a specific thing to look up by name, e.g. 'fishing' — use
            instead of relation when the speaker names the thing
    """
    if not ctx.deps.speaker_id:
        return "no speaker identified"
    context = await ctx.deps.tools.memory.get_context(
        ctx.deps.speaker_id, relation or "", entity or ""
    )
    return context or "nothing stored about this speaker yet"


async def remember_about_speaker(
    ctx: RunContext[RunDeps], relation: Relation, object: str
) -> str:
    """Immediately record one durable fact about the current speaker.
    Most facts are captured automatically from the conversation, so
    reach for this only when you want to be certain something lasting
    is saved right away — their job, where they live, what they like
    or dislike. One fact per call. Use set_speaker_name, not this
    tool, for their name.

    Args:
        relation: how the speaker relates to the object
        object: short noun phrase for the thing, e.g. 'fishing', 'plumber',
            'fort collins'
    """
    return await ctx.deps.tools.memory.remember(ctx.deps.speaker_id, relation, object)


async def get_current_time(ctx: RunContext[RunDeps]) -> str:
    """Get the current local date and time. Use when you need the precise
    time of day (the system prompt only carries the date)."""
    return datetime.now(AGENT_TZ).strftime("%A, %Y-%m-%d %H:%M %Z")


async def fetch_web_page(ctx: RunContext[RunDeps], url: str) -> str:
    """Fetch a public HTML page and return its readable content as Markdown.

    Args:
        url: full public http or https URL
    """
    return await ctx.deps.tools.web.fetch_page({"url": url})


async def search_web(ctx: RunContext[RunDeps], query: str, limit: int = 5) -> str:
    """Search the public web for current information. Returns titles, URLs, and snippets.

    Args:
        query: specific web search query
        limit: maximum results, 1 to 10; defaults to 5
    """
    return await ctx.deps.tools.web.search({"query": query, "limit": limit})


async def manage_notes(
    ctx: RunContext[RunDeps],
    action: NoteAction,
    path: str | None = None,
    content: str | None = None,
) -> str:
    """Manage shared Markdown notes and todo lists. Use nested paths to organize notes.
    List or read existing notes; create, replace, or delete a note when the user asks.

    Args:
        action: what to do with the notes
        path: relative path such as todos/home.md; optional only for list
        content: complete Markdown content for create or update
    """
    return await ctx.deps.tools.notes.manage(
        {"action": action, "path": path or "", "content": content or ""}
    )


TOOLS = [
    set_speaker_name,
    recall_topic,
    recall_about_speaker,
    remember_about_speaker,
    get_current_time,
    fetch_web_page,
    search_web,
    manage_notes,
]

TOOL_NAMES = {fn.__name__ for fn in TOOLS}
