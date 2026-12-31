from typing import Literal

from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps

NoteAction = Literal["list", "read", "create", "update", "delete"]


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


tool = Tool(manage_notes, require_parameter_descriptions=True)
