from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps
from .relations import Relation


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


tool = Tool(remember_about_speaker, require_parameter_descriptions=True)
