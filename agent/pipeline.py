"""Pipeline integration for speaker naming."""

import logging

from clients import HttpClient

logger = logging.getLogger(__name__)


class PipelineService:
    """Client for the pipeline service."""

    def __init__(self, http_client: HttpClient, pipeline_url: str) -> None:
        self.http_client = http_client
        self.pipeline_url = pipeline_url.rstrip("/")

    async def set_speaker_name(self, name: str, speaker_id: str | None = None) -> str:
        """Ask the pipeline service to associate a speaker id with a name."""
        if not speaker_id:
            return "no speaker to name"
        try:
            response = await self.http_client.post(
                f"{self.pipeline_url}/speakers/set-label",
                json={"speaker_id": speaker_id, "label": name},
            )
            response.raise_for_status()
            return f"speaker named: {name}"
        except Exception as exc:
            logger.warning("set_speaker_name failed: %s", exc)
            return f"failed to set name: {exc}"
