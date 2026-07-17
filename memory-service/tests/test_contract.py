"""Contract tests: MemoryStore against a real neo4j-agent-memory + Neo4j.

Everything in test_api.py runs against a MagicMock, which can only ever
confirm that we call the library the way we meant to. It cannot tell us
whether the library does what we believe. That gap shipped a memory system
that silently stored nothing for a whole conversation, so these tests hold
the beliefs themselves — against the real library, no fakes.

Run inside the ai-memory container, where Neo4j and the embedding/LLM
config exist:

    docker compose exec -T ai-memory python -m pytest tests/test_contract.py -v

Skipped automatically when there is no Neo4j to talk to.
"""

import uuid

import pytest

from memory import MemoryStore
from models import TurnIn

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def store():
    try:
        from api import _build_memory_client

        client = _build_memory_client()
        await client.connect()
    except Exception as e:  # no Neo4j / no driver / no config
        pytest.skip(f"real memory backend unavailable: {e}")

    yield MemoryStore(client)

    await client.close()


@pytest.fixture
def speaker_id():
    return f"contract-test-{uuid.uuid4()}"


async def _purge(store: MemoryStore, speaker_id: str) -> None:
    execute_write = store.client._client.execute_write

    # Preferences FIRST, and by ownership — never by node identity.
    #
    # add_preference deduplicates on category + similarity across the WHOLE
    # graph, with no user filter (multi_tenant=True only enforces that the
    # kwarg is passed; it scopes nothing). So a test storing a preference a
    # real speaker already holds does not get its own node — it becomes a
    # co-owner of theirs. This purge once read "DETACH DELETE p", and it
    # deleted a real person's preference out from under them.
    #
    # Detach this speaker's link, then delete the node only if nobody else
    # owns it. Run before the User goes, since ownership is how we find them.
    await execute_write(
        """
        MATCH (u:User {identifier: $sid})-[r:HAS_PREFERENCE]->(p:Preference)
        DELETE r
        WITH p
        WHERE NOT (p)<-[:HAS_PREFERENCE]-(:User)
        DETACH DELETE p
        """,
        {"sid": speaker_id},
    )
    # Bind the User on its own line. Folding it into the HAS_CONVERSATION
    # pattern makes the *whole* pattern optional, so a user with no
    # conversation binds u to NULL and the delete silently does nothing.
    await execute_write(
        """
        OPTIONAL MATCH (u:User {identifier: $sid})
        OPTIONAL MATCH (u)-[:HAS_CONVERSATION]->(c:Conversation)
        OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message)
        DETACH DELETE u, c, m
        """,
        {"sid": speaker_id},
    )
    await execute_write(
        "MATCH (f:Fact) WHERE f.subject = $subj DETACH DELETE f",
        {"subj": f"speaker:{speaker_id}"},
    )


async def test_upsert_fact_is_recallable(store, speaker_id):
    """The capability the agent depends on: store a fact, read it back.

    This is the test whose absence let the agent ship with no way to
    remember anything.
    """
    try:
        await store.upsert_memory(speaker_id, "works_as", "site reliability engineer", "fact")

        context = await store.build_context(speaker_id, query="")
        assert "site reliability engineer" in context
        assert "works_as" in context
    finally:
        await _purge(store, speaker_id)


async def test_upsert_preference_is_recallable(store, speaker_id):
    """Note the deliberately absurd values.

    Preference dedup matches on category + similarity across the whole
    graph, ignoring the user. This test used to store ("hobbies",
    "fishing") — which a real speaker also held — so it silently became a
    co-owner of their node instead of making its own, and the purge then
    deleted their preference. Test data here must be text no human would
    ever say. Never use plausible values.
    """
    category = f"contract-test-cat-{uuid.uuid4()}"
    value = f"contract-test-value-{uuid.uuid4()}"
    try:
        await store.upsert_memory(speaker_id, category, value, "preference")

        context = await store.build_context(speaker_id, query="")
        assert value in context
    finally:
        await _purge(store, speaker_id)


async def test_a_fact_can_be_corrected(store, speaker_id):
    """People change jobs. The store has to be able to say so.

    This is the capability the old design could not have. Profiles lived in
    the library's Fact triples, which are world-knowledge asserted by
    competing sources: add_fact overwrites only WHEN $confidence >
    f.confidence, and we always sent the default 1.0. Nothing beats 1.0, so
    every correction was silently dropped and the first answer was final.

    That is correct behavior for a world graph and useless for a profile.
    Profiles now live in User.attributes, where last write wins.
    """
    try:
        await store.upsert_memory(speaker_id, "works_as", "baker", "fact")
        await store.upsert_memory(speaker_id, "works_as", "sommelier", "fact")

        context = await store.build_context(speaker_id, query="")
        assert "sommelier" in context
        assert "baker" not in context, "the correction did not replace the original"
    finally:
        await _purge(store, speaker_id)


async def test_storing_a_fact_does_not_erase_the_name(store, speaker_id):
    """upsert_user REPLACES the attributes dict — it does not merge it.

    Observed, not assumed: upsert_user(attributes={"works_as": "plumber"})
    on a user who had {"name": "Piper"} leaves exactly {"works_as":
    "plumber"}. The name is gone. Every profile write must therefore
    read-modify-write.

    If this fails, someone wrote an attribute without reading the dict
    first, and the speaker's name is being wiped by the act of remembering
    anything else about them.
    """
    try:
        await store.upsert_memory(speaker_id, "user_name", "Piper", "fact")
        await store.upsert_memory(speaker_id, "works_as", "plumber", "fact")

        context = await store.build_context(speaker_id, query="")
        assert "Piper" in context, "storing a fact erased the speaker's name"
        assert "plumber" in context
    finally:
        await _purge(store, speaker_id)


async def test_two_speakers_sharing_a_preference_share_one_node(store, speaker_id):
    """Pins a surprise with teeth: preferences are not per-speaker.

    add_preference dedups on category + similarity across the entire graph.
    There is no user filter, and multi_tenant=True does not add one — it only
    raises when the kwarg is omitted. So when a second speaker states a
    preference the first already holds, no new node is created: the existing
    node gains a second owner.

    In a household this is live. If two people both like fishing they share
    one node, and anything that deletes it for one deletes it for both. This
    is how a contract test erased a real speaker's preference: the test
    became a co-owner, then purged.

    If this ever fails, the library started scoping dedup per user. That is
    good news and means the ownership dance in _purge can go — but check
    before deleting it.
    """
    other = f"{speaker_id}-housemate"
    shared = f"contract-test-shared-{uuid.uuid4()}"
    try:
        await store.upsert_memory(speaker_id, "hobbies", shared, "preference")
        await store.upsert_memory(other, "hobbies", shared, "preference")

        rows = await store.client._client.execute_read(
            "MATCH (p:Preference {preference: $v}) "
            "OPTIONAL MATCH (u:User)-[:HAS_PREFERENCE]->(p) "
            "RETURN p.id AS pid, collect(u.identifier) AS owners",
            {"v": shared},
        )
        assert len(rows) == 1, "expected one shared node, not one per speaker"
        assert set(rows[0]["owners"]) == {speaker_id, other}

        # And the purge must survive it: removing one owner leaves the other.
        await _purge(store, other)
        assert shared in await store.build_context(speaker_id, query="")
    finally:
        await _purge(store, speaker_id)
        await _purge(store, other)


async def test_merging_speakers_keeps_both_profiles(store, speaker_id):
    """A provisional's profile must survive being merged into a known speaker.

    Real path: someone unrecognized says "I work as a plumber", is later
    named, and speaker-id merges the provisional into the canonical id. The
    plumber has to come with them.

    The old Cypher took the target's attributes whole via coalesce and
    dropped the source's. That was survivable when the only attribute was a
    name; profiles live here now, so it would silently lose everything the
    provisional learned.
    """
    other = f"{speaker_id}-provisional"
    try:
        await store.upsert_memory(speaker_id, "user_name", "Piper", "identity")
        await store.upsert_memory(other, "works_as", "plumber", "fact")

        await store.merge_speakers(other, speaker_id)

        context = await store.build_context(speaker_id, query="")
        assert "Piper" in context, "the target's own name was lost in the merge"
        assert "plumber" in context, "the provisional's profile was dropped"
    finally:
        await _purge(store, speaker_id)
        await _purge(store, other)


async def test_saving_turns_does_not_extract_facts(store, speaker_id):
    """Pins the belief that was wrong.

    The service configures LLM extraction, so it is natural to assume that
    saving a turn dense with facts populates long-term memory. It does not:
    extraction yields Entity nodes only, and facts/preferences are
    explicit-write. That is the entire reason remember_about_speaker exists.

    If a library upgrade ever starts extracting facts, this test fails —
    and that failure is the signal to reconsider the explicit tool, not to
    delete the assertion.
    """
    try:
        await store.save_turns(
            speaker_id,
            "contract-session",
            [
                TurnIn(
                    role="user",
                    text="My name is Testy. I work as a plumber and I love kayaking.",
                    speaker_label="Testy",
                )
            ],
        )
        await store.client.long_term.wait_for_extraction(timeout=60)

        assert await store.client.long_term.get_facts_about(f"speaker:{speaker_id}") == []
        assert await store.client.long_term.get_preferences_for(speaker_id) == []

        # The turn itself is still saved and searchable — only the
        # facts-from-turns belief was false.
        turns = await store.search_turns(speaker_id, "plumber", limit=5)
        assert any("plumber" in t["text"] for t in turns)
    finally:
        await _purge(store, speaker_id)
