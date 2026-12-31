from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps


async def search_web(ctx: RunContext[RunDeps], query: str, limit: int = 5) -> str:
    """Search the public web for current information. Returns titles, URLs, and snippets.

    Args:
        query: specific web search query
        limit: maximum results, 1 to 10; defaults to 5
    """
    return await ctx.deps.tools.web.search({"query": query, "limit": limit})


tool = Tool(search_web, require_parameter_descriptions=True)
