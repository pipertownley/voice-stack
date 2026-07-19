"""Contract tests: MemoryStore against real Neo4j + ollama + DeepSeek.

test_api.py runs against fakes and can only confirm we call our own pieces the
way we meant to. It cannot tell us whether Neo4j stores what we think, whether
ollama returns the dimension the vector index expects, or whether the
extraction model actually produces typed facts. Those beliefs live here, no
fakes — the same discipline that once caught a memory system that stored
nothing for a whole conversation.

Run inside the memory-service container, where Neo4j and the embedding/LLM
endpoints are reachable:

    docker compose exec -T memory python -m pytest tests/test_contract.py -v

Skipped automatically when there is no backend to talk to. Uses absurd values
no real housemate would say — test writes share the live graph.
"""

import uuid

import pytest

from memory import Fact
from models import TurnIn

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def store():
    try:
        from memory import build_store

        store = await build_store()
    except Exception as e:  # no Neo4j / no driver / no config
        pytest.skip(f"real memory backend unavailable: {e}")

    yield store

    await store.close()


@pytest.fixture
def speaker_id():
    return f"contract-{uuid.uuid4()}"


async def _purge(store, speaker_id: str) -> None:
    # Delete the speaker and their turns, then any Entity our writes orphaned.
    # Only new-model entities (they carry a `key`); nothing shared is touched,
    # because in this model nothing about a person is a shared node.
    await store.graph._run(
        """
        MATCH (s:Speaker {id: $sid})
        OPTIONAL MATCH (s)-[:HAS_TURN]->(t:Turn)
        DETACH DELETE s, t
        """,
        sid=speaker_id,
    )
    await store.graph._run(
        "MATCH (e:Entity) WHERE e.key IS NOT NULL AND NOT ()-->(e) DELETE e"
    )


async def _relation_names(store, speaker_id: str, relation: str) -> list[str]:
    records = await store.graph._run(
        f"MATCH (:Speaker {{id: $sid}})-[:{relation}]->(e:Entity) RETURN e.name AS name",
        sid=speaker_id,
    )
    return [r["name"] for r in records]


async def _seed_named_turn(store, speaker_id: str, name: str, ts: float = 1.0) -> None:
    """Give a speaker a name the way production does — a turn carrying the voice
    label. The name is derived from the turn stream now, not a node property, so
    a test establishes a name by putting a labelled turn on the speaker.
    """
    await store.graph._run(
        """
        MERGE (s:Speaker {id: $sid})
        CREATE (t:Turn {id: $tid, speaker_id: $sid, role: 'user',
                        speaker_label: $name, text: $name, ts: $ts,
                        extracted: true})
        MERGE (s)-[:HAS_TURN]->(t)
        """,
        sid=speaker_id,
        tid=f"{speaker_id}-name-{name}",
        name=name,
        ts=ts,
    )


async def test_a_turn_is_embedded_and_searchable(store, speaker_id):
    """The one capability we kept from the old library: episodic recall.

    A saved turn is embedded and comes back on a semantically related query —
    not a substring match. If ollama's dimension ever stops matching the
    vector index, the write fails here, not silently at recall time.
    """
    try:
        await store.save_turns(
            speaker_id,
            "contract-session",
            [TurnIn(role="user", text="We rewired the antique zoetrope last Tuesday.")],
        )
        turns = await store.search_turns(speaker_id, "fixing the old zoetrope", limit=5)
        assert any("zoetrope" in t["text"] for t in turns)
    finally:
        await _purge(store, speaker_id)


async def test_a_single_valued_fact_is_corrected(store, speaker_id):
    """People change jobs. WORKS_AS is single-valued, so it repoints.

    The old design could not do this: profiles lived in the library's Fact
    triples, which only overwrite when a new confidence beats the old, and we
    always sent 1.0. Here a correction is just deleting the old edge.
    """
    try:
        await store.assert_fact(speaker_id, "WORKS_AS", "glassblower", "occupation")
        await store.assert_fact(speaker_id, "WORKS_AS", "farrier", "occupation")

        assert await _relation_names(store, speaker_id, "WORKS_AS") == ["farrier"]
        facts = (await store.recall(speaker_id, relation="WORKS_AS")).facts
        assert Fact("WORKS_AS", "farrier") in facts
        assert Fact("WORKS_AS", "glassblower") not in facts
    finally:
        await _purge(store, speaker_id)


async def test_a_multi_valued_preference_accumulates(store, speaker_id):
    """A category holds many: bog snorkelling does not cancel unicycle hockey.

    ENJOYS is multi-valued, and the same value asserted twice is one edge.
    """
    try:
        await store.assert_fact(speaker_id, "ENJOYS", "bog snorkelling", "activity")
        await store.assert_fact(speaker_id, "ENJOYS", "unicycle hockey", "activity")
        await store.assert_fact(speaker_id, "ENJOYS", "bog snorkelling", "activity")

        names = sorted(await _relation_names(store, speaker_id, "ENJOYS"))
        assert names == ["bog snorkelling", "unicycle hockey"]
    finally:
        await _purge(store, speaker_id)


async def test_housemates_share_the_entity_not_the_edge(store, speaker_id):
    """"Likes X" is a fact about a person, not about the world.

    Two housemates who both enjoy the same thing point at one shared Entity
    node with two independent edges. This is the exact shape the old JSON
    profile could not express and spent a merge routine faking. One losing
    interest — deleting their edge — must not touch the other.
    """
    other = f"{speaker_id}-housemate"
    shared = f"contract activity {uuid.uuid4()}"
    try:
        await store.assert_fact(speaker_id, "ENJOYS", shared, "activity")
        await store.assert_fact(other, "ENJOYS", shared, "activity")

        rows = await store.graph._run(
            "MATCH (e:Entity {name: $n}) RETURN count(e) AS nodes", n=shared
        )
        assert rows[0]["nodes"] == 1, "the activity must be one shared node"
        edges = await store.graph._run(
            "MATCH (:Speaker)-[r:ENJOYS]->(:Entity {name: $n}) RETURN count(r) AS edges",
            n=shared,
        )
        assert edges[0]["edges"] == 2, "each speaker holds their own edge"

        # One housemate loses interest; the other still has it.
        await store.graph._run(
            "MATCH (:Speaker {id: $sid})-[r:ENJOYS]->(:Entity {name: $n}) DELETE r",
            sid=other,
            n=shared,
        )
        # Recall the shared activity by naming it as the entity: the owner's
        # edge surfaces, the housemate who dropped their edge gets nothing.
        assert Fact("ENJOYS", shared) in (
            await store.recall(speaker_id, entity=shared)
        ).facts
        assert Fact("ENJOYS", shared) not in (
            await store.recall(other, entity=shared)
        ).facts
    finally:
        await _purge(store, speaker_id)
        await _purge(store, other)


async def test_same_object_different_kinds_is_one_node(store, speaker_id):
    """A thing is identified by its name, not the kind the extractor guessed.

    The extractor labels the same real-world object with different kinds across
    runs ("licorice" as food once, thing another). Keying the Entity on kind too
    would fragment it into separate nodes and quietly break cross-speaker recall
    — two housemates who both like it would point at different nodes. Pin that
    the name alone identifies it.
    """
    obj = f"contract thing {uuid.uuid4()}"
    try:
        await store.assert_fact(speaker_id, "ENJOYS", obj, "activity")
        await store.assert_fact(speaker_id, "ENJOYS", obj, "food")

        rows = await store.graph._run(
            "MATCH (e:Entity {name: $n}) RETURN count(e) AS nodes", n=obj
        )
        assert rows[0]["nodes"] == 1, "the same thing must be one node, whatever its kind"
    finally:
        await _purge(store, speaker_id)


async def test_merging_folds_provisional_into_canonical(store, speaker_id):
    """A provisional speaker's profile survives being merged into a known one.

    Real path: someone unrecognized says "I work as a pearl diver", is later
    named, and speaker-id merges the provisional into the canonical id. The
    job and hobbies come with them; the canonical keeps its own name and its
    own single-valued facts win.
    """
    prov = f"{speaker_id}-provisional"
    canon_hobby = f"contract canon hobby {uuid.uuid4()}"
    prov_hobby = f"contract prov hobby {uuid.uuid4()}"
    try:
        await _seed_named_turn(store, speaker_id, "Quenby")
        await store.assert_fact(speaker_id, "ENJOYS", canon_hobby, "activity")
        await store.assert_fact(prov, "WORKS_AS", "pearl diver", "occupation")
        await store.assert_fact(prov, "ENJOYS", prov_hobby, "activity")

        await store.merge_speakers(prov, speaker_id)

        # Verify the fold in the graph, not through recall — recall is
        # topic-scoped and would need three separate topics to see all of this.
        assert await store.graph.get_name(speaker_id) == "Quenby", "the target's name was lost"
        assert await _relation_names(store, speaker_id, "WORKS_AS") == ["pearl diver"], (
            "the provisional's job was dropped"
        )
        hobbies = sorted(await _relation_names(store, speaker_id, "ENJOYS"))
        assert canon_hobby in hobbies and prov_hobby in hobbies, "hobbies must union"

        gone = await store.graph._run(
            "MATCH (s:Speaker {id: $sid}) RETURN count(s) AS n", sid=prov
        )
        assert gone[0]["n"] == 0, "the provisional speaker should be deleted"
    finally:
        await _purge(store, speaker_id)
        await _purge(store, prov)


async def test_recall_routes_by_relation_entity_or_whole_profile(store, speaker_id):
    """Recall speaks the graph's vocabulary; the query picks the shape.

    This replaces the topic-scoped ambient test and inverts two of its beliefs.
    There, a category word could not find its fact — the job was stored as its
    value and matched only by name — and a no-argument call returned name +
    location only. Here:
      - relation routes on edge type, so "what's my job" finds WORKS_AS whatever
        the job is called — the exact miss that motivated this change;
      - entity still matches a thing by its name;
      - no argument returns the whole typed profile, deliberately.

    A future failure means recall regressed toward the old shape: if the
    category-word-as-entity assertion starts passing the fact through, or the
    no-argument read goes back to hiding facts, memory can no longer answer
    "what do I do" — which is the whole reason for relation routing.
    """
    job = f"quballa-{uuid.uuid4().hex[:8]}"  # single-word keys, cleanly matchable
    hobby = f"znorbling-{uuid.uuid4().hex[:8]}"
    try:
        await _seed_named_turn(store, speaker_id, "Vexil")
        await store.assert_fact(speaker_id, "LIVES_IN", "zathering", "place")
        await store.assert_fact(speaker_id, "WORKS_AS", job, "occupation")
        await store.assert_fact(speaker_id, "ENJOYS", hobby, "activity")

        # By relation: the category finds the fact whatever it is called.
        on_job = (await store.recall(speaker_id, relation="WORKS_AS")).facts
        assert Fact("WORKS_AS", job) in on_job, "relation routing did not surface the job"
        assert Fact("ENJOYS", hobby) not in on_job, "a different relation leaked in"

        on_hobby = (await store.recall(speaker_id, relation="ENJOYS")).facts
        assert Fact("ENJOYS", hobby) in on_hobby
        assert Fact("WORKS_AS", job) not in on_hobby

        # By entity: a thing named directly still matches by name.
        by_name = (await store.recall(speaker_id, entity=job)).facts
        assert Fact("WORKS_AS", job) in by_name

        # The category word as an entity term must NOT find it — that lexical
        # miss is the whole reason relation routing exists.
        assert Fact("WORKS_AS", job) not in (
            await store.recall(speaker_id, entity="job")
        ).facts

        # No argument: the whole typed profile — name and every fact.
        whole = await store.recall(speaker_id)
        assert whole.name == "Vexil"
        assert {Fact("WORKS_AS", job), Fact("ENJOYS", hobby), Fact("LIVES_IN", "zathering")} <= set(
            whole.facts
        ), "the no-argument read must return the whole profile"
    finally:
        await _purge(store, speaker_id)


async def test_saving_turns_then_extracting_forms_typed_facts(store, speaker_id):
    """Pins the belief this whole rebuild inverts.

    The OLD service configured LLM extraction whose output we never read, so
    saving a fact-dense turn populated nothing recallable — the pinned surprise
    was "saving turns extracts entities and nothing else." Here extraction is
    the point: it writes typed edges into our own schema, on the sweep. This
    test drives that path directly (ahead of the idle window) and asserts a
    durable fact became a relationship.

    If this ever stops producing edges — a model change, a prompt regression —
    memory silently stops forming. That is the failure this test exists to
    make loud, and the reason it runs against the real model, not a fake.
    """
    try:
        await store.save_turns(
            speaker_id,
            "contract-session",
            [
                TurnIn(
                    role="user",
                    text="I earn my living as a lighthouse keeper and I love competitive whistling.",
                    speaker_label="Zorpax",
                )
            ],
        )
        formed = await store.extract_for(speaker_id)
        assert formed >= 1, "extraction produced no typed facts from a fact-dense turn"

        facts = (await store.recall(speaker_id, relation="WORKS_AS")).facts
        assert Fact("WORKS_AS", "lighthouse keeper") in facts
    finally:
        await _purge(store, speaker_id)


async def test_provisional_forms_no_facts_until_confirmed(store, speaker_id):
    """The automatic sweep forms no facts from an unconfirmed speaker.

    A provisional voice accumulates turns but no typed edges: a misidentified or
    never-named speaker leaves nothing in the graph. Confirming the speaker (what
    the pipeline does once naming settles who they are) forms the backlog under
    the now-settled id.

    If this regresses — the sweep starts extracting unconfirmed speakers — an
    unheard voice's facts leak onto whatever id happened to catch the turn. That
    leak is the whole reason the gate exists, so make its failure loud.
    """
    try:
        await store.save_turns(
            speaker_id,
            "contract-session",
            [TurnIn(
                role="user",
                text="I earn my keep as a quernstone dresser.",
                speaker_label="Grimwold",
            )],
        )

        # Unconfirmed: invisible to the sweep, so no facts can form automatically.
        backlog_ids = [r["speaker_id"] for r in await store.graph.backlog()]
        assert speaker_id not in backlog_ids, "an unconfirmed speaker is in the sweep backlog"
        assert not (await store.recall(speaker_id)).facts, "facts formed before confirm"

        # Naming settles the identity; confirm forms the backlog under this id.
        formed = await store.confirm(speaker_id)
        assert formed >= 1, "confirm did not form facts from the backlog"
        facts = (await store.recall(speaker_id, relation="WORKS_AS")).facts
        assert any(f.relation == "WORKS_AS" for f in facts), "the confirmed speaker's job did not form"
    finally:
        await _purge(store, speaker_id)


async def test_agent_turn_payload_round_trips_through_the_http_api(store):
    """The exact JSON the agent puts on the wire lands in the graph and reads back.

    The agent-side tests are mocks — they prove what we send, never what the
    service does with it. This drives the real HTTP endpoint against real Neo4j
    with the agent's own payload shape, pinning that a saved turn is stored with
    its fields. An earlier version of this seam quietly carried a `reasoning`
    field the graph never stored; that field is gone now, and this test is the
    place a re-introduced dead field or a dropped one would show up.
    """
    from httpx import ASGITransport, AsyncClient

    from api import create_app

    app = create_app(store=store)
    sid = f"contract-{uuid.uuid4()}"
    try:
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://contract"
            ) as client:
                resp = await client.post(
                    f"/speakers/{sid}/turns",
                    json={
                        "session_id": "contract-session",
                        "turns": [
                            {
                                "role": "user",
                                "speaker_label": "Thuntril",
                                "text": "The brass quokka wants winding at dusk.",
                                "created_at": "2026-07-19T00:00:00+00:00",
                            }
                        ],
                    },
                )
                assert resp.status_code == 200
                assert resp.json()["saved"] == 1

        found = await store.search_turns(sid, "winding the brass quokka", limit=5)
        got = next((t for t in found if "brass quokka" in t["text"]), None)
        assert got is not None, "the agent's turn did not round-trip into the graph"
        assert got["speaker_label"] == "Thuntril"
        assert got["created_at"] == "2026-07-19T00:00:00+00:00"
    finally:
        await _purge(store, sid)


async def test_untrusted_turn_forms_no_facts_even_when_confirmed(store, speaker_id):
    """An untrusted attribution never crystallizes a fact — even on a known speaker.

    This is leak 2: a brief, ambiguous, or near-miss utterance attributed to the
    current (confirmed) speaker must not become their fact. The speaker is
    confirmed, so the permanence gate passes; the per-turn trust flag is the only
    thing between a misattributed sentence and a wrong fact on a real person. If
    this regresses, whoever happens to be talking absorbs a stranger's statements
    into their profile.
    """
    try:
        await store.save_turns(
            speaker_id,
            "contract-session",
            [
                TurnIn(
                    role="user",
                    text="I work as a lamplighter.",
                    speaker_label="Brindlewick",
                    trusted=True,
                ),
                TurnIn(
                    role="user",
                    text="I secretly captain a nuclear submarine.",
                    speaker_label="Brindlewick",
                    trusted=False,
                ),
            ],
        )
        await store.confirm(speaker_id)  # forms the backlog under a known id

        objs = {f.object for f in (await store.recall(speaker_id)).facts}
        assert any("lamplighter" in o for o in objs), "the trusted fact did not form"
        assert not any("submarine" in o for o in objs), "an untrusted turn formed a fact"
    finally:
        await _purge(store, speaker_id)


async def test_embeddings_match_the_vector_index_dimension(store, speaker_id):
    """The vector index is created for a fixed dimension; ollama must agree.

    A model swap that changes the dimension would make every turn write fail.
    Embedder.embed raises on a mismatch, so this is a live check that the
    configured model and index still line up.
    """
    import config

    vec = await store.embedder.embed("a short probe sentence")
    assert len(vec) == config.EMBEDDING_DIMENSIONS
