"""Neo4j access: schema and every Cypher operation, in one place.

We talk to Neo4j through the official driver directly. There is no
object-graph library between us and the database — the old one modelled facts
and preferences as shared world nodes with no per-person scoping, which is the
whole reason this service was rebuilt.

Relationship types are interpolated into query text by name, because Cypher
cannot parameterize a relationship type. Every such interpolation draws from
schema.RELATIONS and nowhere else; the extractor's output is validated against
that set before it arrives here.
"""

import time

from neo4j import AsyncGraphDatabase

import config
from log_config import get_logger
from schema import RELATIONS, SINGLE_VALUED, entity_key

logger = get_logger(__name__)


class Graph:
    def __init__(self, driver) -> None:
        self._driver = driver

    @classmethod
    def connect(cls) -> "Graph":
        driver = AsyncGraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        )
        return cls(driver)

    async def close(self) -> None:
        await self._driver.close()

    async def _run(self, query: str, **params):
        result = await self._driver.execute_query(
            query, parameters_=params, database_=config.NEO4J_DATABASE
        )
        return result.records

    # --- schema -----------------------------------------------------------

    async def ensure_schema(self) -> None:
        await self._run("RETURN 1")  # fail fast if unreachable
        statements = [
            "CREATE CONSTRAINT speaker_id IF NOT EXISTS "
            "FOR (s:Speaker) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT turn_id IF NOT EXISTS "
            "FOR (t:Turn) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT entity_key IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.key IS UNIQUE",
            "CREATE INDEX turn_backlog IF NOT EXISTS "
            "FOR (t:Turn) ON (t.extracted, t.speaker_id)",
            # Dimension must be a literal in CREATE VECTOR INDEX — it cannot be
            # parameterized. It comes from config (an int), never user input.
            f"CREATE VECTOR INDEX turn_embedding_idx IF NOT EXISTS "
            f"FOR (t:Turn) ON (t.embedding) OPTIONS {{indexConfig: {{"
            f"`vector.dimensions`: {config.EMBEDDING_DIMENSIONS}, "
            f"`vector.similarity_function`: 'cosine'}}}}",
            # Entities are canonical keys ("fishing", "plumber"), not prose, so
            # topic recall matches them lexically through Neo4j's own full-text
            # index — no embeddings on nodes, no second vector index.
            "CREATE FULLTEXT INDEX entity_name_idx IF NOT EXISTS "
            "FOR (e:Entity) ON EACH [e.name]",
        ]
        for stmt in statements:
            await self._run(stmt)
        logger.info("schema ensured")

    async def health_check(self) -> bool:
        await self._run("RETURN 1 AS ok")
        return True

    # --- turns ------------------------------------------------------------

    async def save_turn(
        self,
        turn_id: str,
        speaker_id: str,
        session_id: str,
        role: str,
        text: str,
        speaker_label: str | None,
        embedding: list[float],
        created_at: str | None,
        trusted: bool = True,
    ) -> None:
        await self._run(
            """
            MERGE (s:Speaker {id: $sid})
              ON CREATE SET s.created_at = $now, s.confirmed = false
            CREATE (t:Turn {
                id: $tid, speaker_id: $sid, session_id: $session,
                role: $role, text: $text, speaker_label: $label,
                embedding: $embedding, created_at: coalesce($created_at, $now),
                ts: $ts, extracted: false, trusted: $trusted
            })
            MERGE (s)-[:HAS_TURN]->(t)
            """,
            sid=speaker_id,
            tid=turn_id,
            session=session_id,
            role=role,
            text=text,
            label=speaker_label,
            embedding=embedding,
            created_at=created_at,
            trusted=trusted,
            now=_now_iso(),
            ts=time.time(),
        )

    async def search_turns(
        self, speaker_id: str, query_vec: list[float], limit: int
    ) -> list[dict]:
        # Oversample: the vector index is global, and the per-speaker filter
        # runs after retrieval, so ask for more neighbours than we need.
        k = max(limit * 5, 20)
        records = await self._run(
            """
            CALL db.index.vector.queryNodes('turn_embedding_idx', $k, $qvec)
              YIELD node, score
            WHERE node.speaker_id = $sid
            RETURN node.text AS text, node.role AS role,
                   node.speaker_label AS speaker_label,
                   node.created_at AS created_at, score
            ORDER BY score DESC
            LIMIT $limit
            """,
            k=k,
            qvec=query_vec,
            sid=speaker_id,
            limit=limit,
        )
        return [dict(r) for r in records]

    # --- extraction backlog ----------------------------------------------

    async def backlog(self) -> list[dict]:
        """Per-speaker un-extracted turn counts and the newest turn's time.

        Confirmed speakers only. A provisional speaker accumulates turns but the
        automatic sweep never forms facts from them — extraction waits until the
        identity is settled (see set_confirmed). A misidentified or never-named
        voice therefore leaves no typed facts behind.
        """
        records = await self._run(
            """
            MATCH (s:Speaker {confirmed: true})-[:HAS_TURN]->(t:Turn {extracted: false})
            RETURN t.speaker_id AS speaker_id, count(t) AS count,
                   max(t.ts) AS newest_ts
            """
        )
        return [dict(r) for r in records]

    async def set_confirmed(self, speaker_id: str) -> None:
        """Mark a speaker permanent: naming or resolution settled who they are.

        Idempotent. From here the sweep may form facts from their turns; before
        it, a provisional's turns sit un-extracted and disposable.
        """
        await self._run(
            """
            MERGE (s:Speaker {id: $sid})
              ON CREATE SET s.created_at = $now
            SET s.confirmed = true
            """,
            sid=speaker_id,
            now=_now_iso(),
        )

    async def unextracted_turns(self, speaker_id: str) -> list[dict]:
        records = await self._run(
            """
            MATCH (t:Turn {speaker_id: $sid, extracted: false})
            RETURN t.id AS id, t.role AS role, t.text AS text,
                   coalesce(t.trusted, true) AS trusted
            ORDER BY t.ts ASC
            """,
            sid=speaker_id,
        )
        return [dict(r) for r in records]

    async def mark_extracted(self, turn_ids: list[str]) -> None:
        if not turn_ids:
            return
        await self._run(
            "MATCH (t:Turn) WHERE t.id IN $ids SET t.extracted = true",
            ids=turn_ids,
        )

    # --- speaker profile --------------------------------------------------

    async def get_name(self, speaker_id: str) -> str | None:
        """The speaker's name, read off their turns — the label the voice service
        stamped on each one.

        No name is stored on the Speaker node; the turn stream is the one home.
        The most recent real label wins, so a rename lands the moment they next
        speak. The placeholder labels an unidentified speaker carries are ignored.
        """
        records = await self._run(
            """
            MATCH (s:Speaker {id: $sid})-[:HAS_TURN]->(t:Turn)
            WHERE t.speaker_label IS NOT NULL
              AND NOT t.speaker_label IN ['Unknown', 'Unknown User']
            RETURN t.speaker_label AS name
            ORDER BY t.ts DESC
            LIMIT 1
            """,
            sid=speaker_id,
        )
        return records[0]["name"] if records else None

    async def upsert_relation(
        self,
        speaker_id: str,
        relation: str,
        kind: str,
        obj: str,
        source_turn: str | None = None,
    ) -> None:
        if relation not in RELATIONS:
            raise ValueError(f"unknown relation {relation!r}")

        # Single-valued predicates (one job, one home at a time) replace: drop
        # any existing edge of this type before creating the new one, so a
        # correction takes. Multi-valued ones accumulate via MERGE.
        if relation in SINGLE_VALUED:
            await self._run(
                f"MATCH (s:Speaker {{id: $sid}})-[r:{relation}]->(:Entity) DELETE r",
                sid=speaker_id,
            )

        await self._run(
            f"""
            MERGE (s:Speaker {{id: $sid}})
              ON CREATE SET s.created_at = $now, s.confirmed = false
            MERGE (e:Entity {{key: $key}})
              ON CREATE SET e.kind = $kind, e.name = $name
            MERGE (s)-[rel:{relation}]->(e)
              ON CREATE SET rel.since = $now, rel.source_turn = $turn
            SET rel.confidence = 1.0
            """,
            sid=speaker_id,
            key=entity_key(obj),
            kind=kind,
            name=obj.strip().lower(),
            turn=source_turn,
            now=_now_iso(),
        )

    async def get_profile(self, speaker_id: str) -> dict:
        """The speaker's typed edges. The name is not here — it lives on the
        turns; read it with get_name."""
        records = await self._run(
            """
            MATCH (s:Speaker {id: $sid})
            OPTIONAL MATCH (s)-[r]->(e:Entity)
            RETURN collect({relation: type(r), name: e.name, kind: e.kind}) AS edges
            """,
            sid=speaker_id,
        )
        if not records:
            return {"edges": []}
        edges = [e for e in records[0]["edges"] if e["relation"] is not None]
        return {"edges": edges}

    async def edges_by_relation(self, speaker_id: str, relation: str) -> list[dict]:
        """The speaker's edges of one relation type — 'what's my job' -> WORKS_AS.

        Routes on the relation, not on the entity's name, so a category question
        finds the fact whatever the stored value is called. The relation is
        validated against the closed set before it is interpolated into the
        query by name, the same rule every write follows.
        """
        if relation not in RELATIONS:
            return []
        records = await self._run(
            f"""
            MATCH (s:Speaker {{id: $sid}})-[r:{relation}]->(e:Entity)
            RETURN type(r) AS relation, e.name AS name
            ORDER BY coalesce(r.since, '') DESC
            """,
            sid=speaker_id,
        )
        return [dict(r) for r in records]

    async def edges_matching(
        self, speaker_id: str, topic: str, limit: int
    ) -> list[dict]:
        """The speaker's own facts whose entity matches a topic by name.

        Routes on the entity's name: from the speaker, out to the things they
        relate to, kept to those whose name matches the term in the full-text
        index. Only this speaker's edges — no other people. Use when the speaker
        names a thing ("fishing"); use edges_by_relation for a category ("job").
        """
        topic = _lucene_escape(topic)
        if not topic:
            return []
        records = await self._run(
            """
            CALL db.index.fulltext.queryNodes('entity_name_idx', $topic)
              YIELD node, score
            MATCH (s:Speaker {id: $sid})-[r]->(node)
            RETURN type(r) AS relation, node.name AS name, score
            ORDER BY score DESC
            LIMIT $limit
            """,
            topic=topic,
            sid=speaker_id,
            limit=limit,
        )
        return [dict(r) for r in records]

    # --- merge ------------------------------------------------------------

    async def merge(self, source: str, target: str) -> None:
        """Fold the source speaker into the target, then delete the source.

        Turns move wholesale. Entity edges union, except single-valued ones
        where the target wins if it already has one — it is the established
        identity; the source is usually a provisional a session old. A trivial
        rewire in a graph; the old JSON model needed hand-written merge Cypher
        reaching into a private client to fake it.
        """
        # No name to carry: it rides on the turns, which move below, so the
        # merged speaker's name follows their conversation automatically.

        # Turns.
        await self._run(
            """
            MATCH (src:Speaker {id: $source})-[hr:HAS_TURN]->(t:Turn)
            MATCH (tgt:Speaker {id: $target})
            SET t.speaker_id = $target
            MERGE (tgt)-[:HAS_TURN]->(t)
            DELETE hr
            """,
            source=source,
            target=target,
        )

        # Entity edges, per relation type.
        for relation in RELATIONS:
            if relation in SINGLE_VALUED and await self._has_relation(target, relation):
                # Target already holds this single-valued fact; drop source's.
                await self._run(
                    f"MATCH (src:Speaker {{id: $source}})-[r:{relation}]->(:Entity) DELETE r",
                    source=source,
                )
                continue
            await self._run(
                f"""
                MATCH (src:Speaker {{id: $source}})-[r:{relation}]->(e:Entity)
                MATCH (tgt:Speaker {{id: $target}})
                MERGE (tgt)-[nr:{relation}]->(e)
                  ON CREATE SET nr = properties(r)
                DELETE r
                """,
                source=source,
                target=target,
            )

        await self._run(
            "MATCH (src:Speaker {id: $source}) DETACH DELETE src", source=source
        )
        logger.info("merged speaker", source=source, target=target)

    async def _has_relation(self, speaker_id: str, relation: str) -> bool:
        records = await self._run(
            f"MATCH (s:Speaker {{id: $sid}})-[r:{relation}]->(:Entity) "
            f"RETURN count(r) AS n",
            sid=speaker_id,
        )
        return bool(records) and records[0]["n"] > 0


_LUCENE_SPECIAL = set(r'+-&|!(){}[]^"~*?:\/')


def _lucene_escape(topic: str) -> str:
    """Make a free-text topic safe as a Lucene query string.

    The topic comes from the agent (ultimately from conversation), so it can
    carry characters the full-text parser treats as operators. Escape each with
    a backslash; the query then matches the words literally instead of throwing.
    """
    out = []
    for ch in topic.strip():
        if ch in _LUCENE_SPECIAL:
            out.append("\\")
        out.append(ch)
    return "".join(out)


def _now_iso() -> str:
    # Local import keeps the module's time budget honest: only save_turn and
    # the sweep care about wall-clock, and they read config-driven cadence.
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
