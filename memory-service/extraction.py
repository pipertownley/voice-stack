"""Passive extraction: read a speaker's turns, return statements about them.

This is what makes memory form without the agent choosing to. It runs on the
background sweep, never the request path, over a batch of a speaker's turns at
once — so the model sees enough context to resolve "it"/"that" and catch a
fact stated across two turns, and we spend one LLM call per conversational
burst instead of one per utterance.

The LLM is DeepSeek's OpenAI-compatible chat API, called directly with httpx.
Its job is narrow: pull durable facts the *speaker* stated about *themselves*
into our closed relation vocabulary. Third parties, questions, and transient
chit-chat are dropped.
"""

import json
from dataclasses import dataclass

import httpx

import config
from log_config import get_logger
from schema import ALLOWED_RELATIONS, ENTITY_KINDS

logger = get_logger(__name__)


@dataclass(frozen=True)
class Statement:
    relation: str
    obj: str
    kind: str


_SYSTEM_PROMPT = (
    "You extract durable facts a speaker states about THEMSELVES from a "
    "transcript, for a long-term memory graph. Return only lasting facts "
    "(job, home, hobbies, tastes, ongoing interests) — never questions, "
    "transient state, or facts about other people.\n\n"
    "Reply with a JSON object: {\"statements\": [{\"relation\", \"object\", "
    "\"kind\"}]}. Use an empty list if nothing durable was said.\n\n"
    f"relation must be one of: {', '.join(sorted(ALLOWED_RELATIONS))}.\n"
    f"kind must be one of: {', '.join(ENTITY_KINDS)}.\n"
    "object is a short lowercase noun phrase (e.g. \"fishing\", \"plumber\", "
    "\"fort collins\"). WORKS_AS takes an occupation; LIVES_IN takes a place; "
    "ENJOYS/DISLIKES/INTERESTED_IN take an activity, topic or thing."
)


class Extractor:
    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=config.LLM_BASE_URL.rstrip("/"),
            headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
            timeout=60.0,
        )

    async def extract(self, turns: list[dict], speaker_name: str | None) -> list[Statement]:
        """turns: [{role, text}] in order. Returns validated statements."""
        transcript = self._render(turns, speaker_name)
        if not transcript.strip():
            return []

        resp = await self._client.post(
            "/chat/completions",
            json={
                "model": config.LLM_MODEL,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": transcript},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0,
                "max_tokens": 800,
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return self._parse(content)

    def _render(self, turns: list[dict], speaker_name: str | None) -> str:
        who = speaker_name or "Speaker"
        lines = []
        for t in turns:
            label = who if t.get("role") != "agent" else "Agent"
            text = (t.get("text") or "").strip()
            if text:
                lines.append(f"{label}: {text}")
        header = f"The speaker is {speaker_name}.\n\n" if speaker_name else ""
        return header + "\n".join(lines)

    def _parse(self, content: str) -> list[Statement]:
        try:
            data = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            logger.warning("extraction returned non-JSON", content=content[:200])
            return []

        out: list[Statement] = []
        for item in data.get("statements", []):
            if not isinstance(item, dict):
                continue
            relation = str(item.get("relation", "")).strip().upper()
            obj = str(item.get("object", "")).strip()
            kind = str(item.get("kind", "")).strip().lower()
            # Drop anything outside the vocabulary rather than trust the model.
            # relation especially: it is interpolated into Cypher by name.
            if relation not in ALLOWED_RELATIONS or not obj:
                continue
            if kind not in ENTITY_KINDS:
                kind = "thing"
            out.append(Statement(relation=relation, obj=obj, kind=kind))
        return out

    async def close(self) -> None:
        await self._client.aclose()
