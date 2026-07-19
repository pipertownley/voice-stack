"""Memory service client: save conversation turns, recall topics, fetch speaker context."""

import logging
import urllib.parse
from collections import defaultdict
from typing import Any

from clients import HttpClient
from tool_results import tool_error

logger = logging.getLogger(__name__)


def attribute_turns(
    turns: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group turns by the speaker responsible for each.

    A user turn is attributed to its own speaker_id. The agent's replies are
    attributed to the most recent identified user — the user it answered.

    A user turn with no speaker_id has no owner: memory keys on the id and there
    is none, so it is dropped. Crucially it does NOT reset the current speaker —
    the turns that follow still attribute to the last identified user rather than
    being blackholed until the next identified turn.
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
    """Client for the memory service and conversation persistence."""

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

    async def recall_topic(self, query: str, speaker_id: str | None = None) -> str:
        if not speaker_id:
            return "no speaker to search turns for"

        try:
            response = await self.http_client.post(
                self._speaker_url(speaker_id, "/turns/search"),
                json={"query": query, "limit": 10},
            )
            response.raise_for_status()
            items = response.json()
            if not items:
                return "no matching conversation turns found"

            lines = []
            for t in items:
                who = t.get("speaker_label") or "Unknown"
                role = "Agent" if t.get("role") == "agent" else who
                lines.append(f"[{role}]: {t['text']}")
            return "\n".join(lines)
        except Exception as e:
            logger.warning("recall_topic failed: %s", e)
            return tool_error("searching past conversations")

    async def remember(
        self,
        speaker_id: str | None,
        relation: str,
        obj: str,
    ) -> str:
        """Assert one durable fact about a speaker, immediately.

        The memory-service forms most facts on its own, from a background
        extraction sweep over saved turns — so this is the explicit path for
        when the agent wants something recorded right away rather than waiting
        for the sweep. It maps to one typed edge: (speaker)-[relation]->(obj).
        Naming still goes through set_speaker_name, which also labels the voice.
        """
        if not speaker_id:
            return "no speaker to remember about"
        if not relation or not obj:
            return "need both a relation and an object to remember"

        try:
            response = await self.http_client.post(
                self._speaker_url(speaker_id, "/assert"),
                json={"relation": relation, "object": obj},
            )
            response.raise_for_status()
            logger.info("asserted %s for speaker %s", relation, speaker_id)
            return f"remembered: {relation} {obj}"
        except Exception as e:
            logger.warning("remember failed: %s", e)
            return tool_error("saving what the speaker told you")

    async def get_context(
        self, speaker_id: str, relation: str = "", entity: str = ""
    ) -> str:
        if not speaker_id:
            return ""
        try:
            params: dict[str, Any] = {}
            if relation:
                params["relation"] = relation
            if entity:
                params["entity"] = entity
            response = await self.http_client.get(
                self._speaker_url(speaker_id, "/context"),
                params=params,
            )
            response.raise_for_status()
            return response.json().get("context", "")
        except Exception:
            logger.warning("get_context failed", exc_info=True)
            return ""
