"""Per-speaker memory operations on top of a shared neo4j-agent-memory client.

The library scopes writes per call (``user_identifier=`` on messages and
preferences) rather than per client, so one shared ``MemoryClient`` serves
every speaker. Reads are scoped through user-linked queries
(``get_preferences_for``), fact subjects, and message metadata filters —
the library's own ``get_context()`` is graph-wide and would blend
knowledge across household members, so context is assembled here instead.
"""

import json
from typing import Any

from log_config import get_logger

logger = get_logger(__name__)

# A voice-stack session can contain several speakers, but a library
# Conversation carries exactly one user_identifier — so each speaker gets
# their own conversation per session.
def _conversation_session(session_id: str, speaker_id: str) -> str:
    return f"{session_id}::{speaker_id}"


# audio-pipeline posts the name as `user_name` after a set-label
# (router.rs), and build_context reads it back as `name`. The wire word and
# the stored word differ; this is the only place that knows both.
_ATTRIBUTE_ALIASES = {"user_name": "name"}


def _attribute_key(key: str) -> str:
    return _ATTRIBUTE_ALIASES.get(key, key)


def _content_str(content: Any) -> str:
    return content if isinstance(content, str) else json.dumps(content)


class MemoryStore:
    def __init__(self, client) -> None:
        self.client = client

    async def health_check(self) -> bool:
        await self.client.query.cypher("RETURN 1 AS ok")
        return True

    async def save_turns(self, speaker_id: str, session_id: str, turns: list) -> int:
        saved = 0
        for turn in turns:
            metadata = {"speaker_id": speaker_id}
            if turn.speaker_label:
                metadata["speaker_label"] = turn.speaker_label
            if turn.reasoning:
                metadata["reasoning"] = turn.reasoning
            await self.client.short_term.add_message(
                session_id=_conversation_session(session_id, speaker_id),
                role="assistant" if turn.role == "agent" else turn.role,
                content=turn.text,
                metadata=metadata,
                user_identifier=speaker_id,
            )
            saved += 1
        return saved

    async def search_turns(self, speaker_id: str, query: str, limit: int) -> list[dict]:
        messages = await self.client.short_term.search_messages(
            query,
            limit=limit,
            metadata_filters={"speaker_id": speaker_id},
        )
        results = []
        for m in messages:
            role = "agent" if m.role.value == "assistant" else m.role.value
            results.append(
                {
                    "role": role,
                    "speaker_label": m.metadata.get("speaker_label"),
                    "text": m.content,
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
            )
        return results

    async def build_context(self, speaker_id: str, query: str) -> str:
        parts: list[str] = []

        user = await self.client.users.get_user(speaker_id)
        attributes = dict(user.attributes) if user and user.attributes else {}

        # Popped, not read: the name gets its own sentence, and printing it
        # again under "known facts" is the duplicate the old is_named filter
        # existed to hide.
        name = attributes.pop("name", None)
        if name:
            parts.append(f"The speaker's name is {name}.")

        if attributes:
            lines = [f"- {k}: {v}" for k, v in attributes.items()]
            parts.append("Known facts about the speaker:\n" + "\n".join(lines))

        preferences = await self.client.long_term.get_preferences_for(speaker_id)
        if preferences:
            lines = [f"- [{p.category}] {p.preference}" for p in preferences]
            parts.append("Speaker preferences:\n" + "\n".join(lines))

        if query:
            turns = await self.search_turns(speaker_id, query, limit=8)
            if turns:
                lines = []
                for t in turns:
                    who = "Agent" if t["role"] == "agent" else (t["speaker_label"] or "Speaker")
                    lines.append(f"[{who}]: {t['text']}")
                parts.append("Relevant past conversation:\n" + "\n".join(lines))

        return "\n\n".join(parts)

    async def upsert_memory(self, speaker_id: str, key: str, content: Any, category: str) -> None:
        """Store one thing about a speaker.

        Preferences append: a category holds many, and "fishing" does not
        cancel "woodworking". Everything else is a profile attribute and
        replaces the previous value, because people change jobs.

        Profile attributes deliberately do not use the library's facts. Those
        are subject-predicate-object triples in a shared world graph, scoped
        to nobody, where add_fact overwrites only when the new confidence
        beats the old — correct for knowledge asserted by competing sources,
        useless for "where does this speaker work". Storing profiles there
        meant inventing a fake `speaker:<uuid>` subject to fake the scoping,
        and it made corrections impossible.
        """
        text = _content_str(content)

        if category == "preference":
            await self.client.users.upsert_user(identifier=speaker_id)
            await self.client.long_term.add_preference(
                category=key,
                preference=text,
                user_identifier=speaker_id,
            )
            return

        await self._set_attribute(speaker_id, _attribute_key(key), text)

    async def _set_attribute(self, speaker_id: str, key: str, value: str) -> None:
        """Write one profile attribute, preserving the rest.

        upsert_user REPLACES the attributes dict rather than merging it —
        observed, not assumed: writing {"works_as": "plumber"} onto a user
        holding {"name": "Piper"} leaves exactly {"works_as": "plumber"}.
        So every write reads first. Never call upsert_user with a partial
        dict; it erases the speaker's name.
        """
        user = await self.client.users.get_user(speaker_id)
        attributes = dict(user.attributes) if user and user.attributes else {}
        attributes[key] = value
        await self.client.users.upsert_user(identifier=speaker_id, attributes=attributes)

    async def merge_speakers(self, source: str, target: str) -> None:
        # The library has no user-merge operation and its public cypher()
        # is read-only, so this reaches into the bolt client. Pinned to
        # neo4j-agent-memory==0.5.0; revisit on upgrade. Speaker ids are
        # UUIDs, so string replace() on serialized metadata/session ids
        # cannot collide with other content.
        execute_write = self.client._client.execute_write

        # Attributes merge key-by-key, in Python, because attributes_json is
        # a serialized dict: a Cypher coalesce takes one side whole and drops
        # the other. That mattered little when the only attribute was a name;
        # it now holds the speaker's profile, so a provisional who just said
        # "I work as a plumber" would lose it on being merged into a known
        # speaker. The target wins conflicts — it is the established identity
        # and the source is usually one session old.
        src = await self.client.users.get_user(source)
        tgt = await self.client.users.get_user(target)
        merged = {
            **(dict(src.attributes) if src and src.attributes else {}),
            **(dict(tgt.attributes) if tgt and tgt.attributes else {}),
        }
        await self.client.users.upsert_user(
            identifier=target, attributes=merged or None
        )
        await execute_write(
            """
            MATCH (s:User {identifier: $source})-[r:HAS_CONVERSATION]->(c:Conversation)
            MATCH (t:User {identifier: $target})
            MERGE (t)-[:HAS_CONVERSATION]->(c)
            SET c.user_identifier = $target,
                c.session_id = replace(c.session_id, $source, $target)
            DELETE r
            """,
            {"source": source, "target": target},
        )
        await execute_write(
            """
            MATCH (s:User {identifier: $source})-[r:HAS_PREFERENCE]->(p:Preference)
            MATCH (t:User {identifier: $target})
            MERGE (t)-[:HAS_PREFERENCE]->(p)
            DELETE r
            """,
            {"source": source, "target": target},
        )
        await execute_write(
            """
            MATCH (m:Message)
            WHERE m.metadata CONTAINS $source
            SET m.metadata = replace(m.metadata, $source, $target)
            """,
            {"source": source, "target": target},
        )
        await execute_write(
            "MATCH (s:User {identifier: $source}) DETACH DELETE s",
            {"source": source},
        )
        logger.info("merged speaker memories", source=source, target=target)
