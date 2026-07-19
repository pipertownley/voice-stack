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


async def test_context_routes_by_relation(api_client, graph):
    # relation given -> only that relation's edges, found by edge type (not by
    # the entity's name). The rest of the profile stays shut, and no turns are
    # stapled on: facts and transcript stay separate.
    graph.name = "Piper"  # get_name derives this off the turns
    graph.edges_by_relation_result = [{"relation": "WORKS_AS", "name": "plumber"}]
    graph.search_result = [{"role": "user", "speaker_label": "Piper", "text": "the pizza place"}]

    resp = await api_client.get(f"/speakers/{SPEAKER}/context", params={"relation": "works_as"})
    context = resp.json()["context"]
    assert "The speaker's name is Piper." in context
    assert "works as plumber" in context
    assert graph.by_relation[0] == {"speaker_id": SPEAKER, "relation": "WORKS_AS"}
    assert "pizza place" not in context  # no turn stapling
    assert graph.searched == []


async def test_context_routes_by_entity(api_client, graph):
    # entity given -> edges matched by the entity's name, via edges_matching.
    graph.edges_matching_result = [{"relation": "ENJOYS", "name": "fishing", "score": 1.0}]

    resp = await api_client.get(f"/speakers/{SPEAKER}/context", params={"entity": "fishing"})
    context = resp.json()["context"]
    assert "enjoys fishing" in context
    assert graph.matched[0]["topic"] == "fishing"
    assert graph.by_relation == []


async def test_context_without_args_returns_whole_profile(api_client, graph):
    # No relation, no entity -> the whole typed profile: name and every edge.
    # Bounded because typed facts are few, not a turn dump.
    graph.name = "Piper"  # get_name derives this off the turns
    graph.profile = {
        "edges": [
            {"relation": "LIVES_IN", "name": "fort collins", "kind": "place"},
            {"relation": "ENJOYS", "name": "fishing", "kind": "activity"},
        ],
    }
    resp = await api_client.get(f"/speakers/{SPEAKER}/context")
    context = resp.json()["context"]
    assert "The speaker's name is Piper." in context
    assert "lives in fort collins" in context
    assert "enjoys fishing" in context
    assert graph.searched == []
    assert graph.matched == [] and graph.by_relation == []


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


async def test_extract_skips_untrusted_turns(store, graph, extractor):
    graph.unextracted = [
        {"id": "t1", "role": "user", "text": "I'm a trapeze rigger", "trusted": True},
        {"id": "t2", "role": "user", "text": "wait who am i", "trusted": False},
    ]
    extractor.result = [Statement(relation="WORKS_AS", obj="trapeze rigger", kind="occupation")]

    n = await store.extract_for(SPEAKER)
    # Only the trusted turn reached the extractor's transcript.
    assert extractor.seen["turns"] == [graph.unextracted[0]]
    assert n == 1
    # Both turns are marked processed so the untrusted one clears the backlog.
    assert graph.marked == ["t1", "t2"]


async def test_extract_all_untrusted_calls_no_extractor_and_forms_nothing(store, graph, extractor):
    graph.unextracted = [{"id": "t1", "role": "user", "text": "misheard", "trusted": False}]
    extractor.result = [Statement(relation="ENJOYS", obj="misheard", kind="activity")]

    n = await store.extract_for(SPEAKER)
    assert n == 0
    assert extractor.seen is None, "the extractor must not run on untrusted-only turns"
    assert graph.marked == ["t1"]


async def test_merge_routes(api_client, graph):
    resp = await api_client.post(f"/speakers/{SPEAKER}/merge-into/{TARGET}", json={})
    assert resp.status_code == 200
    assert graph.merged == [(SPEAKER, TARGET)]
    # The target is now permanent and its moved backlog must be allowed to form.
    assert graph.confirmed == [TARGET]


async def test_confirm_marks_permanent_and_extracts_backlog(api_client, graph, extractor):
    graph.unextracted = [{"id": "t1", "role": "user", "text": "I dowse for opals"}]
    extractor.result = [Statement(relation="WORKS_AS", obj="opal dowser", kind="occupation")]

    resp = await api_client.post(f"/speakers/{SPEAKER}/confirm")
    assert resp.status_code == 200
    assert resp.json()["statements"] == 1
    assert graph.confirmed == [SPEAKER]  # marked permanent
    assert graph.upserts[0]["relation"] == "WORKS_AS"  # backlog extracted
    assert graph.marked == ["t1"]
