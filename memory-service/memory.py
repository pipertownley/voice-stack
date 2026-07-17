"""MemoryStore: the operations the HTTP API exposes, over the graph.

Ties three pieces together — the Neo4j graph, the embedder, and the extractor.
Turns are saved and embedded immediately; the typed knowledge graph fills in
behind the conversation, on the sweep's schedule, never on the request path.
"""

import uuid

from embeddings import Embedder
from extraction import Extractor
from graph import Graph
from log_config import get_logger
from schema import DEFAULT_KIND, RELATIONS

logger = get_logger(__name__)


class MemoryStore:
    def __init__(self, graph: Graph, embedder: Embedder, extractor: Extractor) -> None:
        self.graph = graph
        self.embedder = embedder
        self.extractor = extractor

    async def health_check(self) -> bool:
        return await self.graph.health_check()

    # --- turns ------------------------------------------------------------

    async def save_turns(self, speaker_id: str, session_id: str, turns: list) -> int:
        saved = 0
        for turn in turns:
            text = turn.text or ""
            embedding = await self.embedder.embed(text) if text.strip() else None
            if embedding is None:
                # Nothing to embed and nothing to recall; skip silently.
                continue
            await self.graph.save_turn(
                turn_id=str(uuid.uuid4()),
                speaker_id=speaker_id,
                session_id=session_id,
                role="agent" if turn.role == "agent" else "user",
                text=text,
                speaker_label=turn.speaker_label,
                embedding=embedding,
                created_at=turn.created_at,
            )
            saved += 1
        return saved

    async def search_turns(self, speaker_id: str, query: str, limit: int) -> list[dict]:
        if not query.strip():
            return []
        query_vec = await self.embedder.embed(query)
        return await self.graph.search_turns(speaker_id, query_vec, limit)

    # --- recall -----------------------------------------------------------

    async def build_context(self, speaker_id: str, query: str) -> str:
        """Assemble what the agent should know about this speaker.

        The speaker's own profile, each shared trait annotated with the
        housemate who shares it (the graph-aware one-hop walk), plus — if a
        query is given — the turns most relevant to it.
        """
        parts: list[str] = []
        profile = await self.graph.get_profile(speaker_id)

        if profile["name"]:
            parts.append(f"The speaker's name is {profile['name']}.")

        # Graph-aware recall: annotate each thing the speaker relates to with
        # any other named housemate who shares it — "enjoys fishing (also Alex)".
        connections = await self.graph.connections(speaker_id)
        shared: dict[tuple[str, str], list[str]] = {
            (c["relation"], c["entity"]): c["others"] for c in connections
        }

        grouped: dict[str, list[str]] = {}
        for edge in profile["edges"]:
            grouped.setdefault(edge["relation"], []).append(edge["name"])
        if grouped:
            lines = []
            for relation, names in grouped.items():
                phrase = RELATIONS[relation].phrase if relation in RELATIONS else relation.lower()
                rendered = []
                for name in sorted(set(names)):
                    others = shared.get((relation, name))
                    if others:
                        rendered.append(f"{name} (also {', '.join(sorted(others))})")
                    else:
                        rendered.append(name)
                lines.append(f"- {phrase} {', '.join(rendered)}")
            parts.append("Known about the speaker:\n" + "\n".join(lines))

        if query:
            turns = await self.search_turns(speaker_id, query, limit=8)
            if turns:
                lines = []
                for t in turns:
                    who = "Agent" if t["role"] == "agent" else (t.get("speaker_label") or "Speaker")
                    lines.append(f"[{who}]: {t['text']}")
                parts.append("Relevant past conversation:\n" + "\n".join(lines))

        return "\n\n".join(parts)

    # --- profile writes ---------------------------------------------------

    async def set_name(self, speaker_id: str, name: str) -> None:
        await self.graph.set_name(speaker_id, name)

    async def assert_fact(
        self, speaker_id: str, relation: str, obj: str, kind: str = "thing"
    ) -> None:
        """Explicit write path: the agent asserts one thing directly.

        The background sweep is the default and the safety net; this is for
        when the agent is told something and wants it recorded immediately.
        """
        relation = relation.strip().upper()
        if relation not in RELATIONS:
            raise ValueError(f"unknown relation {relation!r}")
        if not kind or kind == "thing":
            kind = DEFAULT_KIND.get(relation, "thing")
        await self.graph.upsert_relation(speaker_id, relation, kind, obj)

    async def merge_speakers(self, source: str, target: str) -> None:
        await self.graph.merge(source, target)

    # --- extraction (driven by the sweep, or triggered directly) ----------

    async def extract_for(self, speaker_id: str) -> int:
        """Extract typed facts from a speaker's un-extracted turns.

        Marks the turns processed whether or not anything was found, so the
        backlog clears and the sweep does not reprocess them forever.
        """
        turns = await self.graph.unextracted_turns(speaker_id)
        if not turns:
            return 0
        name = await self.graph.get_name(speaker_id)
        statements = await self.extractor.extract(turns, name)
        for st in statements:
            await self.graph.upsert_relation(speaker_id, st.relation, st.kind, st.obj)
        await self.graph.mark_extracted([t["id"] for t in turns])
        logger.info(
            "extracted for speaker",
            speaker_id=speaker_id,
            turns=len(turns),
            statements=len(statements),
        )
        return len(statements)

    async def close(self) -> None:
        await self.embedder.close()
        await self.extractor.close()
        await self.graph.close()


async def build_store() -> MemoryStore:
    """Construct a store wired to the real dependencies, schema ensured."""
    graph = Graph.connect()
    await graph.ensure_schema()
    return MemoryStore(graph, Embedder(), Extractor())
