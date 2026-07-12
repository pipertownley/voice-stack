"""Memory service: remember/recall facts and load/save conversations."""

import json
import logging
import urllib.parse
from collections import defaultdict
from typing import Any

from clients import HttpClient
from embed import EmbedService

logger = logging.getLogger(__name__)


class MemoryService:
    """Client for the ai-memory service and conversation persistence."""

    def __init__(
        self,
        http_client: HttpClient,
        embed_service: EmbedService,
        ai_memory_url: str,
    ) -> None:
        self.http_client = http_client
        self.embed_service = embed_service
        self.ai_memory_url = ai_memory_url.rstrip("/")

    async def remember_fact(
        self,
        key: str,
        content: Any,
        category: str = "general",
        scope: str = "private",
        speaker_id: str | None = None,
        agent_id: str | None = None,
    ) -> str:
        if not speaker_id:
            return "no speaker to associate fact with"

        text = content if isinstance(content, str) else json.dumps(content)
        embedding = await self.embed_service.embed_text(f"{key}: {text}")

        headers: dict[str, str] = {}
        if scope != "shared" and agent_id:
            headers["X-Agent-Id"] = agent_id

        try:
            response = await self.http_client.post(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/memories",
                json={
                    "key": key,
                    "content": content,
                    "category": category,
                    "scope": scope,
                    "embedding": embedding,
                },
                headers=headers,
            )
            response.raise_for_status()
            return f"remembered: {key}"
        except Exception as e:
            logger.warning("remember_fact failed: %s", e)
            return f"failed to remember: {e}"

    async def recall_fact(
        self,
        query: str,
        speaker_id: str | None = None,
        agent_id: str | None = None,
    ) -> str:
        if not speaker_id:
            return "no speaker to recall facts for"

        embedding = await self.embed_service.embed_text(query)

        headers: dict[str, str] = {}
        if agent_id:
            headers["X-Agent-Id"] = agent_id

        try:
            response = await self.http_client.post(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/memories/search",
                json={"query_embedding": embedding, "limit": 5},
                headers=headers,
            )
            response.raise_for_status()
            items = response.json()
            if not items:
                return "no matching memories found"

            lines = []
            for m in items:
                val = m["content"]
                val_str = val if isinstance(val, str) else json.dumps(val)
                distance = m.get("distance", 1.0)
                relevance = max(0.0, 1.0 - distance)
                lines.append(f"{m['key']}: {val_str} [{m.get('category', 'general')}] (relevance: {relevance:.2f})")
            return "\n".join(lines)
        except Exception as e:
            logger.warning("recall_fact failed: %s", e)
            return f"failed to recall: {e}"

    async def recall_all_facts(
        self,
        speaker_id: str | None = None,
        agent_id: str | None = None,
    ) -> str:
        if not speaker_id:
            return "no speaker"

        headers: dict[str, str] = {}
        if agent_id:
            headers["X-Agent-Id"] = agent_id

        try:
            response = await self.http_client.get(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/memories",
                headers=headers,
            )
            response.raise_for_status()
            items = response.json()
            if not items:
                return "no memories stored"

            lines = []
            for m in items:
                key = m.get("key", "unknown")
                content = m.get("content", "")
                content_str = content if isinstance(content, str) else json.dumps(content)
                lines.append(f"{key}: {content_str} [{m.get('category', 'general')}]")
            return "\n".join(lines)
        except Exception as e:
            logger.warning("recall_all_facts failed: %s", e)
            return f"failed: {e}"

    async def recall_conversation(
        self,
        query: str,
        speaker_id: str | None = None,
    ) -> str:
        if not speaker_id:
            return "no speaker to search turns for"

        embedding = await self.embed_service.embed_text(query)

        try:
            response = await self.http_client.post(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/turns/search",
                json={"query_embedding": embedding, "limit": 10},
                headers={"X-Agent-Id": "agent"},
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
            logger.warning("recall_conversation failed: %s", e)
            return f"failed to recall conversation: {e}"

    async def save_conversation_turns(
        self,
        turns: list[dict[str, Any]],
        agent_id: str | None = None,
        session_id: str = "_session_",
    ) -> None:
        if not turns:
            return

        await self.embed_service.embed_conversation_turns(turns)

        speakers: dict[str, list[dict[str, Any]]] = defaultdict(list)
        current_sid: str | None = None
        for turn in turns:
            if turn.get("role") == "user":
                current_sid = turn.get("speaker_id")
            if current_sid:
                speakers[current_sid].append(turn)

        for sid, speaker_turns in speakers.items():
            embeddings = [t.get("embedding") for t in speaker_turns]
            payload = {
                "session_id": session_id,
                "turns": [
                    {
                        "speaker_id": sid,
                        "session_id": session_id,
                        "role": "agent" if t.get("role") == "agent" else "user",
                        "speaker_label": t.get("speaker"),
                        "text": t.get("text", ""),
                        "reasoning": t.get("reasoning"),
                        **({"created_at": t["created_at"]} if t.get("created_at") else {}),
                    }
                    for t in speaker_turns
                ],
                "embeddings": embeddings,
            }

            headers: dict[str, str] = {}
            if agent_id:
                headers["X-Agent-Id"] = agent_id

            try:
                response = await self.http_client.post(
                    f"{self.ai_memory_url}/speakers/{urllib.parse.quote(sid, safe='')}/turns",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                logger.info("saved conversation for speaker %s (%d turns)", sid, len(speaker_turns))
            except Exception as e:
                logger.warning("failed to save conversation for speaker %s: %s", sid, e)

    async def load_conversation(self, speaker_id: str) -> str:
        if not speaker_id:
            return ""

        try:
            response = await self.http_client.get(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/turns",
                params={"limit": 50},
                headers={"X-Agent-Id": "agent"},
            )
            response.raise_for_status()
            turns = response.json()
            if not turns:
                return ""

            lines = []
            for t in turns:
                who = t.get("speaker_label") or "Unknown"
                role = "Agent" if t.get("role") == "agent" else who
                lines.append(f"[{role}]: {t['text']}")
            return "\n".join(lines)
        except Exception:
            logger.warning("load_conversation failed", exc_info=True)
            return ""

    async def get_summary(self, speaker_id: str) -> dict | None:
        if not speaker_id:
            return None
        try:
            response = await self.http_client.get(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/summary",
            )
            response.raise_for_status()
            return response.json()
        except Exception:
            logger.warning("get_summary failed", exc_info=True)
            return None

    async def get_undreamed_turns(
        self, speaker_id: str, after: str | None = None, limit: int = 20
    ) -> tuple[str, str | None]:
        if not speaker_id:
            return ("", None)
        try:
            params: dict[str, Any] = {"limit": limit}
            if after:
                params["after"] = after
            response = await self.http_client.get(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/turns",
                params=params,
            )
            response.raise_for_status()
            turns = response.json()
            if not turns:
                return ("", None)
            lines = []
            for t in turns:
                who = t.get("speaker_label") or "Unknown"
                role = "Agent" if t.get("role") == "agent" else who
                lines.append(f"[{role}]: {t['text']}")
            last_created_at = turns[-1].get("created_at")
            return ("\n".join(lines), last_created_at)
        except Exception:
            logger.warning("get_undreamed_turns failed", exc_info=True)
            return ("", None)

    async def recall_topic(self, query: str, speaker_id: str | None = None) -> str:
        if not speaker_id:
            return "no speaker to search turns for"

        embedding = await self.embed_service.embed_text(query)

        try:
            response = await self.http_client.post(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/turns/search",
                json={"query_embedding": embedding, "limit": 10},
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
            return f"failed to recall: {e}"

    async def upsert_summary(
        self,
        speaker_id: str,
        summary: str,
        dreamed_up_to: str | None = None,
    ) -> bool:
        if not speaker_id:
            return False
        try:
            payload: dict[str, Any] = {"summary": summary}
            if dreamed_up_to:
                payload["dreamed_up_to"] = dreamed_up_to
            response = await self.http_client.put(
                f"{self.ai_memory_url}/speakers/{urllib.parse.quote(speaker_id, safe='')}/summary",
                json=payload,
            )
            response.raise_for_status()
            logger.info("upserted summary for speaker %s (%d chars)", speaker_id, len(summary))
            return True
        except Exception as e:
            logger.warning("upsert_summary failed: %s", e)
            return False

    async def prune_old_turns(self, window_days: int = 30) -> bool:
        try:
            response = await self.http_client.post(
                f"{self.ai_memory_url}/turns/prune",
                json={"window_days": window_days},
            )
            response.raise_for_status()
            result = response.json()
            pruned = result.get("pruned", 0)
            if pruned:
                logger.info("pruned %d old conversation turns", pruned)
            return True
        except Exception as e:
            logger.warning("prune_old_turns failed: %s", e)
            return False

    async def get_dreamable_speakers(self) -> list[dict]:
        try:
            response = await self.http_client.get(
                f"{self.ai_memory_url}/speakers/dreamable",
            )
            response.raise_for_status()
            return response.json()
        except Exception:
            logger.warning("get_dreamable_speakers failed", exc_info=True)
            return []
