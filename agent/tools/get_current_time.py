from datetime import datetime

from pydantic_ai import RunContext, Tool

from config import AGENT_TZ

from .dependencies import RunDeps


async def get_current_time(ctx: RunContext[RunDeps]) -> str:
    """Get the current local date and time. Use when you need the precise
    time of day (the system prompt only carries the date)."""
    return datetime.now(AGENT_TZ).strftime("%A, %Y-%m-%d %H:%M %Z")


tool = Tool(get_current_time, require_parameter_descriptions=True)
