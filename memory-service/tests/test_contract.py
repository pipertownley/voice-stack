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
    # Preferences hang off the User, so deleting the User orphans rather
    # than removes them; they have to go explicitly.
    await execute_write(
        """
        MATCH (p:Preference)
        WHERE p.user_identifier = $sid OR NOT (p)<-[:HAS_PREFERENCE]-(:User)
        DETACH DELETE p
        """,
        {"sid": speaker_id},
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
    try:
        await store.upsert_memory(speaker_id, "hobbies", "fishing", "preference")

        context = await store.build_context(speaker_id, query="")
        assert "fishing" in context
    finally:
        await _purge(store, speaker_id)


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
