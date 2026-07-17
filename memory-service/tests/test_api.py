from unittest.mock import call

from conftest import make_message, make_user

SPEAKER = "11111111-1111-1111-1111-111111111111"
TARGET = "22222222-2222-2222-2222-222222222222"


async def test_health(api_client, fake_client):
    resp = await api_client.get("/health")
    assert resp.status_code == 200
    fake_client.query.cypher.assert_awaited_once()


async def test_save_turns_maps_roles_and_scopes(api_client, fake_client):
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/turns",
        json={
            "session_id": "sess-1",
            "turns": [
                {"role": "user", "text": "hi", "speaker_label": "Piper"},
                {"role": "agent", "text": "hello", "reasoning": "greet back"},
            ],
            "embeddings": [[0.1], [0.2]],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"saved": 2}

    calls = fake_client.short_term.add_message.await_args_list
    assert calls[0] == call(
        session_id=f"sess-1::{SPEAKER}",
        role="user",
        content="hi",
        metadata={"speaker_id": SPEAKER, "speaker_label": "Piper"},
        user_identifier=SPEAKER,
    )
    assert calls[1].kwargs["role"] == "assistant"
    assert calls[1].kwargs["metadata"]["reasoning"] == "greet back"


async def test_search_turns_filters_by_speaker(api_client, fake_client):
    fake_client.short_term.search_messages.return_value = [
        make_message("assistant", "we talked about pizza", {"speaker_id": SPEAKER}),
        make_message("user", "I love pizza", {"speaker_id": SPEAKER, "speaker_label": "Piper"}),
    ]
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/turns/search", json={"query": "pizza", "limit": 5}
    )
    assert resp.status_code == 200
    items = resp.json()
    assert items[0]["role"] == "agent"
    assert items[1] == {
        "role": "user",
        "speaker_label": "Piper",
        "text": "I love pizza",
        "created_at": "2026-07-15T12:00:00+00:00",
    }
    kwargs = fake_client.short_term.search_messages.await_args.kwargs
    assert kwargs["metadata_filters"] == {"speaker_id": SPEAKER}
    assert kwargs["limit"] == 5


async def test_context_assembles_scoped_sections(api_client, fake_client):
    fake_client.users.get_user.return_value = make_user(
        {
            "name": "Piper",
            "works_on": "voice stack",
            "preferences": {"food": ["loves Italian"]},
        }
    )
    fake_client.short_term.search_messages.return_value = [
        make_message("user", "remember the pizza place", {"speaker_label": "Piper"})
    ]

    resp = await api_client.get(f"/speakers/{SPEAKER}/context", params={"query": "dinner"})
    assert resp.status_code == 200
    context = resp.json()["context"]
    assert "The speaker's name is Piper." in context
    assert "works_on: voice stack" in context
    assert "[food] loves Italian" in context
    assert "[Piper]: remember the pizza place" in context

    # Everything about a speaker is on the speaker. The shared world graph —
    # facts and Preference nodes alike — is never read.
    fake_client.long_term.get_facts_about.assert_not_awaited()
    fake_client.long_term.get_preferences_for.assert_not_awaited()


async def test_context_without_query_skips_message_search(api_client, fake_client):
    resp = await api_client.get(f"/speakers/{SPEAKER}/context")
    assert resp.status_code == 200
    fake_client.short_term.search_messages.assert_not_awaited()


async def test_upsert_user_name_memory(api_client, fake_client):
    """audio-pipeline posts `user_name`; it is stored as `name`.

    The wire word and the stored word differ (router.rs writes user_name,
    build_context reads name), so the alias is load-bearing dispatch.
    """
    fake_client.users.get_user.return_value = make_user({"works_on": "voice stack"})

    resp = await api_client.post(
        f"/speakers/{SPEAKER}/memories",
        json={"key": "user_name", "content": "Piper", "category": "identity",
              "scope": "shared", "embedding": [0.1, 0.2]},
        headers={"X-Agent-Id": "audio-pipeline"},
    )
    assert resp.status_code == 200
    # Read-modify-write: upsert_user replaces the dict, so the existing
    # attribute has to be carried through or it is erased.
    fake_client.users.upsert_user.assert_awaited_once_with(
        identifier=SPEAKER, attributes={"works_on": "voice stack", "name": "Piper"}
    )
    fake_client.long_term.add_fact.assert_not_awaited()
    fake_client.long_term.add_entity.assert_not_awaited()


async def test_upsert_preference_memory(api_client, fake_client):
    """Preferences are stored on the speaker, not as shared nodes.

    "Likes fishing" is a fact about a person. The library's add_preference
    makes the statement itself a node and dedups it across the whole graph,
    so two housemates who both like fishing end up co-owning one node —
    along with its SUPERSEDED_BY, confidence and validity. One of them
    losing interest would retire it for the other.
    """
    fake_client.users.get_user.return_value = make_user(
        {"preferences": {"food": ["loves Italian"]}}
    )

    resp = await api_client.post(
        f"/speakers/{SPEAKER}/memories",
        json={"key": "food", "content": "hates olives", "category": "preference"},
    )
    assert resp.status_code == 200
    # Appended within the category, not replacing it.
    fake_client.users.upsert_user.assert_awaited_once_with(
        identifier=SPEAKER,
        attributes={"preferences": {"food": ["loves Italian", "hates olives"]}},
    )
    fake_client.long_term.add_preference.assert_not_awaited()


async def test_upsert_generic_fact_serializes_json_content(api_client, fake_client):
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/memories",
        json={"key": "address", "content": {"city": "Portland"}},
    )
    assert resp.status_code == 200
    fake_client.users.upsert_user.assert_awaited_once_with(
        identifier=SPEAKER, attributes={"address": '{"city": "Portland"}'}
    )


async def test_context_prints_the_name_once(api_client, fake_client):
    """The name is an attribute like any other, and must not print twice.

    It gets its own sentence, so build_context pops it before listing the
    rest. Read the dict without popping and the speaker is introduced and
    then re-announced as a fact about themselves.
    """
    fake_client.users.get_user.return_value = make_user(
        {"name": "Piper", "works_on": "voice stack"}
    )
    fake_client.long_term.get_preferences_for.return_value = []

    resp = await api_client.get(f"/speakers/{SPEAKER}/context")
    assert resp.status_code == 200
    context = resp.json()["context"]
    assert context.count("Piper") == 1
    assert "works_on: voice stack" in context


async def test_merge_speakers_repoints_graph(api_client, fake_client):
    resp = await api_client.post(f"/speakers/{SPEAKER}/merge-into/{TARGET}", json={})
    assert resp.status_code == 200

    queries = [c.args[0] for c in fake_client._client.execute_write.await_args_list]
    joined = "\n".join(queries)
    assert "HAS_CONVERSATION" in joined
    assert "m.metadata CONTAINS $source" in joined
    assert "DETACH DELETE s" in joined
    # No HAS_PREFERENCE repointing: preferences ride the attributes dict now
    # and move with the User. Merged in Python, since a Cypher coalesce takes
    # one side whole. Covered for real in
    # test_contract.py::test_merging_speakers_keeps_both_profiles.
    assert "HAS_PREFERENCE" not in joined
    fake_client.users.upsert_user.assert_awaited_once_with(
        identifier=TARGET, attributes=None
    )
