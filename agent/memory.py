"""Memory service client: save conversation turns, recall topics, fetch speaker context."""

import logging
import urllib.parse
from collections import defaultdict
from typing import Any

from clients import HttpClient
from tool_results import tool_error

logger = logging.getLogger(__name__)


class MemoryService:
    """Client for the ai-memory service and conversation persistence."""

    def __init__(
        self,
        http_client: HttpClient,
        ai_memory_url: str,
    ) -> None:
        self.http_client = http_client
        self.ai_memory_url = ai_memory_url.rstrip("/")

    def _speaker_url(self, speaker_id: str, path: str) -> str:
        return f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}{path}"

    async def save_conversation_turns(
        self,
        turns: list[dict[str, Any]],
        agent_id: str | None = None,
        session_id: str = "_session_",
    ) -> None:
        if not turns:
            return

        speakers: dict[str, list[dict[str, Any]]] = defaultdict(list)
        current_sid: str | None = None
        for turn in turns:
            if turn.get("role") == "user":
                current_sid = turn.get("speaker_id")
            if current_sid:
                speakers[current_sid].append(turn)

        for sid, speaker_turns in speakers.items():
            payload = {
                "session_id": session_id,
                "turns": [
                    {
                        "role": "agent" if t.get("role") == "agent" else "user",
                        "speaker_label": t.get("speaker"),
                        "text": t.get("text", ""),
                        "reasoning": t.get("reasoning"),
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
        key: str,
        content: str,
        category: str = "fact",
    ) -> str:
        """Store one durable fact or preference about a speaker.

        The library extracts entities from saved turns but never facts or
        preferences, so nothing reaches long-term memory unless it is
        written explicitly through here.
        """
        if not speaker_id:
            return "no speaker to remember about"
        if not key or not content:
            return "need both a key and content to remember"
        if key == "user_name":
            # The service special-cases this key, but naming a speaker also
            # has to label them in voice-identity or the voice is never
            # recognized again. set_speaker_name does both; this does not.
            return "use set_speaker_name to record a speaker's name"

        try:
            response = await self.http_client.post(
                self._speaker_url(speaker_id, "/memories"),
                json={"key": key, "content": content, "category": category},
            )
            response.raise_for_status()
            logger.info("remembered %s for speaker %s", key, speaker_id)
            return f"remembered: {key} = {content}"
        except Exception as e:
            logger.warning("remember failed: %s", e)
            return tool_error("saving what the speaker told you")

    async def get_context(self, speaker_id: str, query: str = "") -> str:
        if not speaker_id:
            return ""
        try:
            params: dict[str, Any] = {}
            if query:
                params["query"] = query
            response = await self.http_client.get(
                self._speaker_url(speaker_id, "/context"),
                params=params,
            )
            response.raise_for_status()
            return response.json().get("context", "")
        except Exception:
            logger.warning("get_context failed", exc_info=True)
            return ""
