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

    # Preferences live on the User now, so deleting the User takes them with
    # it. There is nothing to detach and nothing shared to protect — which is
    # the point. This purge once deleted Preference nodes outright and erased
    # a real person's fishing, because a test storing the same words became a
    # co-owner of their node.
    #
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


async def test_housemates_keep_independent_preferences(store, speaker_id):
    """"Likes fishing" is a fact about a person, not about the world.

    Two people liking fishing are two facts that happen to point at the same
    thing in the world. The library models the statement itself as a node and
    hangs owners off it, so a second speaker stating a preference the first
    holds gains co-ownership of their node rather than getting one of their
    own — and everything on that node is then shared: SUPERSEDED_BY,
    confidence, validity. One housemate losing interest in fishing would
    retire it for the other, because get_preferences_for filters on a
    relationship living on the shared node.

    That is why preferences are stored on each speaker instead. This is the
    test that would have caught a contract test erasing a real person's
    fishing preference by becoming its co-owner and then deleting it.
    """
    other = f"{speaker_id}-housemate"
    shared = f"contract-test-shared-{uuid.uuid4()}"
    try:
        await store.upsert_memory(speaker_id, "hobbies", shared, "preference")
        await store.upsert_memory(other, "hobbies", shared, "preference")

        assert shared in await store.build_context(speaker_id, query="")
        assert shared in await store.build_context(other, query="")

        # Removing it for one housemate must not touch the other.
        await _purge(store, other)
        assert shared in await store.build_context(speaker_id, query="")
        assert shared not in await store.build_context(other, query="")

        # And no shared Preference node was created at all.
        rows = await store.client._client.execute_read(
            "MATCH (p:Preference {preference: $v}) RETURN count(p) AS n", {"v": shared}
        )
        assert rows[0]["n"] == 0, "preferences must not be nodes shared between people"
    finally:
        await _purge(store, speaker_id)
        await _purge(store, other)


async def test_preferences_append_within_a_category(store, speaker_id):
    """A category holds many: fishing does not cancel woodworking.

    This is the whole reason preferences are lists rather than scalars, and
    the reason they are not treated like profile facts, where the last write
    replaces the previous one.
    """
    a = f"contract-test-a-{uuid.uuid4()}"
    b = f"contract-test-b-{uuid.uuid4()}"
    try:
        await store.upsert_memory(speaker_id, "hobbies", a, "preference")
        await store.upsert_memory(speaker_id, "hobbies", b, "preference")

        context = await store.build_context(speaker_id, query="")
        assert a in context
        assert b in context
    finally:
        await _purge(store, speaker_id)


async def test_the_same_preference_twice_is_stored_once(store, speaker_id):
    """Saying it again is not a second liking."""
    value = f"contract-test-dupe-{uuid.uuid4()}"
    try:
        await store.upsert_memory(speaker_id, "hobbies", value, "preference")
        await store.upsert_memory(speaker_id, "hobbies", value, "preference")

        context = await store.build_context(speaker_id, query="")
        assert context.count(value) == 1
    finally:
        await _purge(store, speaker_id)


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
    mine = f"contract-test-mine-{uuid.uuid4()}"
    theirs = f"contract-test-theirs-{uuid.uuid4()}"
    try:
        await store.upsert_memory(speaker_id, "user_name", "Piper", "identity")
        await store.upsert_memory(speaker_id, "hobbies", mine, "preference")
        await store.upsert_memory(other, "works_as", "plumber", "fact")
        await store.upsert_memory(other, "hobbies", theirs, "preference")

        await store.merge_speakers(other, speaker_id)

        context = await store.build_context(speaker_id, query="")
        assert "Piper" in context, "the target's own name was lost in the merge"
        assert "plumber" in context, "the provisional's profile was dropped"
        # Preference categories must union, not replace. A shallow dict merge
        # would drop one side's whole hobbies list.
        assert mine in context, "the target's own preferences were clobbered"
        assert theirs in context, "the provisional's preferences were dropped"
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
