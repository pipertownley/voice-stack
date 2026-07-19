"""MemoryStore: the operations the HTTP API exposes, over the graph.

Ties three pieces together — the Neo4j graph, the embedder, and the extractor.
Turns are saved and embedded immediately; the typed knowledge graph fills in
behind the conversation, on the sweep's schedule, never on the request path.
"""

import uuid
from dataclasses import dataclass

from embeddings import Embedder
from extraction import Extractor
from graph import Graph
from log_config import get_logger
from schema import DEFAULT_KIND, RELATIONS

logger = get_logger(__name__)


@dataclass(frozen=True)
class Fact:
    """One typed edge, in recall's own vocabulary: the speaker <relation> <object>."""

    relation: str  # the graph relation type, e.g. "WORKS_AS"
    object: str  # the entity's name, e.g. "farrier"


@dataclass(frozen=True)
class Recall:
    """What recall knows about a speaker: their name and their matching facts.

    The result of a recall, before any prose. Tests assert on this; `render`
    turns it into the string the agent reads.
    """

    name: str | None
    facts: list[Fact]


def render(recall: Recall) -> str:
    """Turn a Recall into the prose the agent reads.

    The one place recall becomes English: the name sentence, then each fact as
    "<phrase> <object>" using the relation's reading from schema. A relation not
    in the vocabulary falls back to its lowercased type rather than crashing.
    """
    parts: list[str] = []
    if recall.name:
        parts.append(f"The speaker's name is {recall.name}.")
    lines = []
    for f in recall.facts:
        phrase = RELATIONS[f.relation].phrase if f.relation in RELATIONS else f.relation.lower()
        lines.append(f"- {phrase} {f.object}")
    if lines:
        parts.append("Known about the speaker:\n" + "\n".join(lines))
    return "\n\n".join(parts)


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
                trusted=turn.trusted,
            )
            saved += 1
        return saved

    async def search_turns(self, speaker_id: str, query: str, limit: int) -> list[dict]:
        if not query.strip():
            return []
        query_vec = await self.embedder.embed(query)
        return await self.graph.search_turns(speaker_id, query_vec, limit)

    # --- recall -----------------------------------------------------------

    async def recall(
        self, speaker_id: str, relation: str = "", entity: str = ""
    ) -> Recall:
        """What the agent should know about this speaker, by how it asked.

        Recall speaks the graph's own vocabulary, and the query picks the shape:
          - relation given -> that relation's edges. "What's my job" -> WORKS_AS,
            found whatever the job is called, because the match is on edge type.
          - entity given   -> edges whose entity matches the term by name
            ("fishing"). Use when the speaker names a thing.
          - neither        -> the whole typed profile, every stored edge. The
            honest "what do you know about me": bounded because typed facts are
            few, not a turn dump.

        Returns structured facts, deduped, with the name riding along. No relation
        is hardcoded to always surface; a fact appears because it was asked for by
        relation, matched by name, or included in the no-argument profile read.
        Prose is `render`'s job; episodic wording lives in the turn search, not
        here — facts and transcript stay separate.
        """
        name = await self.graph.get_name(speaker_id)

        relation = (relation or "").strip().upper()
        if relation:
            rows = await self.graph.edges_by_relation(speaker_id, relation)
        elif entity:
            rows = await self.graph.edges_matching(speaker_id, entity, limit=8)
        else:
            rows = (await self.graph.get_profile(speaker_id))["edges"]

        seen: set[tuple[str, str]] = set()
        facts: list[Fact] = []
        for r in rows:
            key = (r["relation"], r["name"])
            if key in seen:
                continue
            seen.add(key)
            facts.append(Fact(relation=r["relation"], object=r["name"]))
        return Recall(name=name, facts=facts)

    async def build_context(
        self, speaker_id: str, relation: str = "", entity: str = ""
    ) -> str:
        """The prose an agent reads: recall this speaker, then render it."""
        return render(await self.recall(speaker_id, relation, entity))

    # --- profile writes ---------------------------------------------------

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

    async def confirm(self, speaker_id: str) -> int:
        """A speaker just became permanent — name it, then form its backlog facts.

        The naming path calls this once the voice-identity service has settled who
        the speaker is. Marking confirmed lets the sweep form facts from here on;
        the immediate extract clears the backlog that piled up while provisional,
        under the now-settled id. Returns the number of facts formed.
        """
        await self.graph.set_confirmed(speaker_id)
        return await self.extract_for(speaker_id)

    async def merge_speakers(self, source: str, target: str) -> None:
        """Fold source into target, then form the target's newly-moved backlog.

        The target is a permanent speaker by construction (resolution and the
        naming-collision path both merge into a known id), so confirm it and
        extract: the provisional's turns, un-extracted while it was provisional,
        now form facts under the canonical id.
        """
        await self.graph.merge(source, target)
        await self.graph.set_confirmed(target)
        await self.extract_for(target)

    # --- extraction (driven by the sweep, or triggered directly) ----------

    async def extract_for(self, speaker_id: str) -> int:
        """Extract typed facts from a speaker's un-extracted turns.

        Only *trusted* turns form facts. An untrusted turn — a near-miss fold,
        an ambiguous or too-short attribution — is a turn we are not sure this
        speaker actually spoke, so it must not crystallize a fact onto them; it
        is excluded from the extraction transcript entirely, not merely skipped
        as a fact source. Every processed turn is marked extracted regardless, so
        untrusted turns clear the backlog instead of being reconsidered forever.
        """
        turns = await self.graph.unextracted_turns(speaker_id)
        if not turns:
            return 0
        trusted = [t for t in turns if t.get("trusted", True)]
        statements = []
        if trusted:
            name = await self.graph.get_name(speaker_id)
            statements = await self.extractor.extract(trusted, name)
            for st in statements:
                await self.graph.upsert_relation(speaker_id, st.relation, st.kind, st.obj)
        await self.graph.mark_extracted([t["id"] for t in turns])
        logger.info(
            "extracted for speaker",
            speaker_id=speaker_id,
            turns=len(turns),
            trusted=len(trusted),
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
