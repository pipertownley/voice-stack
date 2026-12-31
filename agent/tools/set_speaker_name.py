from pydantic_ai import RunContext, Tool, ToolDefinition, ToolReturn

from tool_results import ToolResult

from .dependencies import RunDeps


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


async def prepare_set_speaker_name(
    ctx: RunContext[RunDeps],
    tool_def: ToolDefinition,
) -> ToolDefinition | None:
    known_speaker = bool(ctx.deps.speaker_label and ctx.deps.speaker_label != "Unknown")
    return None if known_speaker else tool_def


tool = Tool(
    set_speaker_name,
    prepare=prepare_set_speaker_name,
    require_parameter_descriptions=True,
)
