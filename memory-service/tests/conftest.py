"""Fakes for the dispatch-layer tests.

These fake our *own* three dependencies — graph, embedder, extractor — so
test_api.py can check routing, role mapping, and argument shaping fast. They
are never evidence about what Neo4j, ollama, or DeepSeek actually do; that is
what test_contract.py pins against the real thing.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from api import create_app
from extraction import Statement
from memory import MemoryStore


class FakeGraph:
    def __init__(self):
        self.saved_turns = []
        self.searched = []
        self.upserts = []
        self.name = None  # what get_name derives off the turns
        self.merged = []
        self.confirmed = []
        self.marked = []
        self.matched = []
        self.by_relation = []
        # Configurable returns:
        self.search_result = []
        self.profile = {"edges": []}
        self.edges_matching_result = []
        self.edges_by_relation_result = []
        self.backlog_data = []
        self.unextracted = []

    async def health_check(self):
        return True

    async def save_turn(self, **kwargs):
        self.saved_turns.append(kwargs)

    async def search_turns(self, speaker_id, query_vec, limit):
        self.searched.append({"speaker_id": speaker_id, "vec": query_vec, "limit": limit})
        return self.search_result

    async def get_name(self, speaker_id):
        return self.name

    async def upsert_relation(self, speaker_id, relation, kind, obj, source_turn=None):
        self.upserts.append(
            {"speaker_id": speaker_id, "relation": relation, "kind": kind, "obj": obj}
        )

    async def get_profile(self, speaker_id):
        return self.profile

    async def edges_matching(self, speaker_id, topic, limit):
        self.matched.append({"speaker_id": speaker_id, "topic": topic, "limit": limit})
        return self.edges_matching_result

    async def edges_by_relation(self, speaker_id, relation):
        self.by_relation.append({"speaker_id": speaker_id, "relation": relation})
        return self.edges_by_relation_result

    async def merge(self, source, target):
        self.merged.append((source, target))

    async def set_confirmed(self, speaker_id):
        self.confirmed.append(speaker_id)

    async def backlog(self):
        return self.backlog_data

    async def unextracted_turns(self, speaker_id):
        return self.unextracted

    async def mark_extracted(self, turn_ids):
        self.marked.extend(turn_ids)

    async def close(self):
        pass


class FakeEmbedder:
    def __init__(self):
        self.embedded = []

    async def embed(self, text):
        self.embedded.append(text)
        return [0.1, 0.2, 0.3]

    async def close(self):
        pass


class FakeExtractor:
    def __init__(self):
        self.result: list[Statement] = []
        self.seen = None

    async def extract(self, turns, speaker_name):
        self.seen = {"turns": turns, "name": speaker_name}
        return self.result

    async def close(self):
        pass


@pytest.fixture
def graph():
    return FakeGraph()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def extractor():
    return FakeExtractor()


@pytest.fixture
def store(graph, embedder, extractor):
    return MemoryStore(graph, embedder, extractor)


@pytest.fixture
async def api_client(store):
    app = create_app(store=store)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        async with app.router.lifespan_context(app):
            yield client
