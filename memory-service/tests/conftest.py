from datetime import datetime, timezone
from enum import Enum
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from api import create_app
from memory import MemoryStore


class FakeRole(Enum):
    USER = "user"
    ASSISTANT = "assistant"


def make_message(role="user", content="hello", metadata=None):
    msg = MagicMock()
    msg.role = FakeRole(role)
    msg.content = content
    msg.metadata = metadata or {}
    msg.created_at = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    return msg


def make_fact(predicate="likes", obj="pizza", metadata=None):
    fact = MagicMock()
    fact.predicate = predicate
    fact.object = obj
    fact.metadata = metadata or {}
    return fact


def make_preference(category="food", preference="loves Italian"):
    pref = MagicMock()
    pref.category = category
    pref.preference = preference
    return pref


def make_user(attributes=None):
    user = MagicMock()
    user.attributes = attributes or {}
    return user


@pytest.fixture
def fake_client():
    client = MagicMock()
    client.short_term = MagicMock()
    client.short_term.add_message = AsyncMock()
    client.short_term.search_messages = AsyncMock(return_value=[])
    client.long_term = MagicMock()
    client.long_term.add_entity = AsyncMock()
    client.long_term.add_fact = AsyncMock()
    client.long_term.add_preference = AsyncMock()
    client.long_term.get_facts_about = AsyncMock(return_value=[])
    client.long_term.get_preferences_for = AsyncMock(return_value=[])
    client.long_term.search_facts = AsyncMock(return_value=[])
    client.users = MagicMock()
    client.users.get_user = AsyncMock(return_value=None)
    client.users.upsert_user = AsyncMock()
    client.query = MagicMock()
    client.query.cypher = AsyncMock(return_value=[{"ok": 1}])
    client._client = MagicMock()
    client._client.execute_write = AsyncMock(return_value=[])
    return client


@pytest.fixture
def store(fake_client):
    return MemoryStore(fake_client)


@pytest.fixture
async def api_client(store):
    app = create_app(store=store)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        async with app.router.lifespan_context(app):
            yield client
