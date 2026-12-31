from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps
from .relations import Relation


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


tool = Tool(recall_about_speaker, require_parameter_descriptions=True)
