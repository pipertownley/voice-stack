"""Dispatch-layer tests: does the API route to the store correctly?

Against fakes, so they only prove we call our own graph/embedder/extractor the
way we meant to — role mapping, argument shaping, which endpoint does what.
What Neo4j/ollama/DeepSeek actually do is pinned in test_contract.py.
"""

import pytest

from extraction import Statement

SPEAKER = "11111111-1111-1111-1111-111111111111"
TARGET = "22222222-2222-2222-2222-222222222222"


async def test_health(api_client):
    resp = await api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_save_turns_embeds_and_maps_roles(api_client, graph, embedder):
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/turns",
        json={
            "session_id": "sess-1",
            "turns": [
                {"role": "user", "text": "hi", "speaker_label": "Piper"},
                {"role": "agent", "text": "hello"},
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"saved": 2}

    # Every turn was embedded and stored, with the role normalized.
    assert embedder.embedded == ["hi", "hello"]
    assert graph.saved_turns[0]["role"] == "user"
    assert graph.saved_turns[0]["speaker_id"] == SPEAKER
    assert graph.saved_turns[0]["speaker_label"] == "Piper"
    assert graph.saved_turns[1]["role"] == "agent"


async def test_save_turns_skips_empty_text(api_client, graph, embedder):
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/turns",
        json={"session_id": "s", "turns": [{"role": "user", "text": "   "}]},
    )
    assert resp.json() == {"saved": 0}
    assert graph.saved_turns == []
    assert embedder.embedded == []  # nothing to embed


async def test_search_embeds_query_and_scopes_to_speaker(api_client, graph, embedder):
    graph.search_result = [
        {"role": "agent", "speaker_label": None, "text": "we talked about pizza"},
        {"role": "user", "speaker_label": "Piper", "text": "I love pizza"},
    ]
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/turns/search", json={"query": "pizza", "limit": 5}
    )
    assert resp.status_code == 200
    assert resp.json()[1]["text"] == "I love pizza"
    assert embedder.embedded == ["pizza"]
    assert graph.searched[0] == {"speaker_id": SPEAKER, "vec": [0.1, 0.2, 0.3], "limit": 5}


async def test_context_assembles_profile_and_conversation(api_client, graph):
    graph.profile = {
        "name": "Piper",
        "edges": [
            {"relation": "WORKS_AS", "name": "plumber", "kind": "occupation"},
            {"relation": "ENJOYS", "name": "fishing", "kind": "activity"},
            {"relation": "ENJOYS", "name": "woodworking", "kind": "activity"},
        ],
    }
    graph.search_result = [{"role": "user", "speaker_label": "Piper", "text": "the pizza place"}]

    resp = await api_client.get(f"/speakers/{SPEAKER}/context", params={"query": "dinner"})
    context = resp.json()["context"]
    assert "The speaker's name is Piper." in context
    assert "works as plumber" in context
    # Multi-valued relation groups its objects on one line.
    assert "enjoys fishing, woodworking" in context
    assert "[Piper]: the pizza place" in context


async def test_context_annotates_shared_entities(api_client, graph):
    graph.profile = {
        "name": "Piper",
        "edges": [{"relation": "ENJOYS", "name": "fishing", "kind": "activity"}],
    }
    graph.connections_data = [
        {"relation": "ENJOYS", "entity": "fishing", "others": ["Alex"]}
    ]
    resp = await api_client.get(f"/speakers/{SPEAKER}/context")
    assert "enjoys fishing (also Alex)" in resp.json()["context"]


async def test_context_without_query_skips_search(api_client, graph, embedder):
    graph.profile = {"name": "Piper", "edges": []}
    resp = await api_client.get(f"/speakers/{SPEAKER}/context")
    assert resp.status_code == 200
    assert graph.searched == []
    assert embedder.embedded == []


async def test_set_name_routes(api_client, graph):
    resp = await api_client.put(f"/speakers/{SPEAKER}/name", json={"name": "Piper"})
    assert resp.status_code == 200
    assert graph.names[SPEAKER] == "Piper"


async def test_assert_routes_and_normalizes_relation(api_client, graph):
    resp = await api_client.post(
        f"/speakers/{SPEAKER}/assert",
        json={"relation": "enjoys", "object": "fishing", "kind": "activity"},
    )
    assert resp.status_code == 200
    assert graph.upserts[0] == {
        "speaker_id": SPEAKER,
        "relation": "ENJOYS",
        "kind": "activity",
        "obj": "fishing",
    }


async def test_assert_rejects_unknown_relation(store):
    # The relation is interpolated into Cypher by name; an unknown one must
    # never reach the graph. Guarded at the store, before any query is built.
    with pytest.raises(ValueError):
        await store.assert_fact(SPEAKER, "MARRIED_TO", "someone", "person")


async def test_extract_upserts_each_statement_and_marks_turns(store, graph, extractor):
    graph.unextracted = [{"id": "t1", "role": "user", "text": "I love kayaking"}]
    extractor.result = [Statement(relation="ENJOYS", obj="kayaking", kind="activity")]

    n = await store.extract_for(SPEAKER)
    assert n == 1
    assert graph.upserts[0]["relation"] == "ENJOYS"
    assert graph.upserts[0]["obj"] == "kayaking"
    # Turns are marked processed so the sweep does not reprocess them.
    assert graph.marked == ["t1"]


async def test_extract_marks_turns_even_when_nothing_found(store, graph, extractor):
    graph.unextracted = [{"id": "t1", "role": "user", "text": "nice weather huh"}]
    extractor.result = []
    n = await store.extract_for(SPEAKER)
    assert n == 0
    assert graph.marked == ["t1"]  # cleared regardless, or the backlog loops forever


async def test_merge_routes(api_client, graph):
    resp = await api_client.post(f"/speakers/{SPEAKER}/merge-into/{TARGET}", json={})
    assert resp.status_code == 200
    assert graph.merged == [(SPEAKER, TARGET)]
