from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps


async def fetch_web_page(ctx: RunContext[RunDeps], url: str) -> str:
    """Fetch a public HTML page and return its readable content as Markdown.

    Args:
        url: full public http or https URL
    """
    return await ctx.deps.tools.web.fetch_page({"url": url})


tool = Tool(fetch_web_page, require_parameter_descriptions=True)
