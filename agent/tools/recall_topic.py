from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps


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


tool = Tool(recall_topic, require_parameter_descriptions=True)
