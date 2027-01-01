"""Built-in tool manifest and shared turn dependencies."""

from . import (
    fetch_web_page,
    get_current_time,
    get_weather,
    manage_notes,
    recall_about_speaker,
    recall_topic,
    remember_about_speaker,
    search_web,
    set_speaker_name,
)
from .dependencies import RunDeps as RunDeps
from .dependencies import ToolService as ToolService

TOOLS = (
    set_speaker_name.tool,
    recall_topic.tool,
    recall_about_speaker.tool,
    remember_about_speaker.tool,
    get_current_time.tool,
    get_weather.tool,
    fetch_web_page.tool,
    search_web.tool,
    manage_notes.tool,
)


def _unique_tool_names(tools) -> frozenset[str]:
    names = frozenset(tool.name for tool in tools)
    if len(names) != len(tools):
        raise ValueError("duplicate built-in tool name")
    return names


TOOL_NAMES = _unique_tool_names(TOOLS)
