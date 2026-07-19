"""Pipeline integration for speaker naming."""

import logging

from clients import HttpClient
from tool_results import ToolResult, tool_error

logger = logging.getLogger(__name__)


class PipelineService:
    """Client for the pipeline service."""

    def __init__(self, http_client: HttpClient, pipeline_url: str) -> None:
        self.http_client = http_client
        self.pipeline_url = pipeline_url.rstrip("/")

    async def set_speaker_name(
        self, name: str, speaker_id: str | None = None
    ) -> ToolResult | str:
        """Ask the pipeline service to associate a speaker id with a name.

        The model-facing text just confirms the name — the merge is invisible to
        it. When a name collision merged this speaker into a canonical one, the
        canonical id rides back in `meta` for the agent's own bookkeeping
        (reassigning session turns, saving this turn under the right id), never
        scraped out of the prose.
        """
        if not speaker_id:
            return "no speaker to name"
        try:
            response = await self.http_client.post(
                f"{self.pipeline_url}/speakers/set-label",
                json={"speaker_id": speaker_id, "label": name},
            )
            response.raise_for_status()
            data = response.json()
            canonical_id = data.get("speaker_id", speaker_id)
            merged = data.get("merged", False)
            return ToolResult(
                text=f"speaker named: {name}",
                meta={"merged": merged, "canonical_id": canonical_id},
            )
        except Exception as exc:
            # The detail belongs in the log, not in the model's mouth.
            logger.warning("set_speaker_name failed: %s", exc)
            return tool_error("saving the speaker's name")
