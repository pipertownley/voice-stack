"""Conversation attribution and persistence through the memory service."""

import logging
import urllib.parse
from collections import defaultdict
from typing import Any

from clients import HttpClient

logger = logging.getLogger(__name__)


def attribute_turns(
    turns: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group turns by the speaker responsible for each.

    A user turn is attributed to its own `speaker_id`. The agent's replies are
    attributed to the most recent identified user — the user it answered. A user
    turn with no speaker_id has no owner, so it is dropped. Crucially it does NOT
    reset the current speaker — the turns that follow still attribute to the last
    identified user rather than being blackholed until the next identified turn.
    """
    speakers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    current_sid: str | None = None
    for turn in turns:
        if turn.get("role") == "user":
            sid = turn.get("speaker_id")
            if not sid:
                # Unknown speaker: nowhere to file this turn, but keep tracking
                # the last identified user so following turns aren't lost.
                continue
            current_sid = sid
        if current_sid:
            speakers[current_sid].append(turn)
    return dict(speakers)


class MemoryService:
    """Client for conversation persistence."""

    def __init__(
        self,
        http_client: HttpClient,
        memory_url: str,
    ) -> None:
        self.http_client = http_client
        self.memory_url = memory_url.rstrip("/")

    def _speaker_url(self, speaker_id: str, path: str) -> str:
        return f"{self.memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}{path}"

    async def save_conversation_turns(
        self,
        turns: list[dict[str, Any]],
        agent_id: str | None = None,
        session_id: str = "_session_",
    ) -> None:
        for sid, speaker_turns in attribute_turns(turns).items():
            payload = {
                "session_id": session_id,
                "turns": [
                    {
                        "role": "agent" if t.get("role") == "agent" else "user",
                        "speaker_label": t.get("speaker"),
                        "text": t.get("text", ""),
                        "trusted": t.get("trusted", True),
                        **({"created_at": t["created_at"]} if t.get("created_at") else {}),
                    }
                    for t in speaker_turns
                ],
            }

            headers: dict[str, str] = {}
            if agent_id:
                headers["X-Agent-Id"] = agent_id

            try:
                response = await self.http_client.post(
                    self._speaker_url(sid, "/turns"),
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                logger.info("saved conversation for speaker %s (%d turns)", sid, len(speaker_turns))
            except Exception as e:
                logger.warning("failed to save conversation for speaker %s: %s", sid, e)
