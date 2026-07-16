"""Pipeline integration for speaker naming."""

import logging

from clients import HttpClient
from tool_results import tool_error

logger = logging.getLogger(__name__)


class PipelineService:
    """Client for the pipeline service."""

    def __init__(self, http_client: HttpClient, pipeline_url: str) -> None:
        self.http_client = http_client
        self.pipeline_url = pipeline_url.rstrip("/")

    async def set_speaker_name(self, name: str, speaker_id: str | None = None) -> str:
        """Ask the pipeline service to associate a speaker id with a name.

        Returns a string indicating the result. If a merge occurred,
        the canonical speaker_id is included.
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
            if merged:
                return f"speaker named: {name} (merged into {canonical_id})"
            return f"speaker named: {name}"
        except Exception as exc:
            # The detail belongs in the log, not in the model's mouth.
            logger.warning("set_speaker_name failed: %s", exc)
            return tool_error("saving the speaker's name")
