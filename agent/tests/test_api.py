"""Tests for FastAPI routes in api.py."""

import os
from unittest.mock import AsyncMock

import pytest

os.environ.setdefault("LLM_URL", "")
os.environ.setdefault("LLM_API_KEY", "")

from fastapi.testclient import TestClient

from api import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"text": "ok"}


def test_list_profiles(client: TestClient) -> None:
    response = client.get("/profiles")
    assert response.status_code == 200
    profiles = response.json()
    assert any(p["id"] == "general" for p in profiles)


def test_get_profile_detail(client: TestClient) -> None:
    response = client.get("/profiles/general")
    assert response.status_code == 200
    profile = response.json()
    assert profile["id"] == "general"
    assert "prompt" in profile


def test_get_profile_detail_missing(client: TestClient) -> None:
    response = client.get("/profiles/does-not-exist")
    assert response.status_code == 404


def test_config_round_trip(client: TestClient) -> None:
    get_response = client.get("/config")
    assert get_response.status_code == 200

    update_response = client.post("/config", json={"thinking_enabled": False, "reasoning_effort": "low"})
    assert update_response.status_code == 200
    data = update_response.json()
    assert data["thinking_enabled"] is False
    assert data["reasoning_effort"] == "low"


def test_config_update_empty(client: TestClient) -> None:
    response = client.post("/config", json={})
    assert response.status_code == 400


def test_receive_segment_fallback(client: TestClient) -> None:
    client.app.state.llm_service.client = None
    client.app.state.memory_service.get_summary = AsyncMock(return_value=None)
    client.app.state.memory_service.get_undreamed_turns = AsyncMock(return_value=("", None))
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    payload = {
        "session_id": "s1",
        "transcript": {"text": "hello"},
        "speaker_id": "u1",
        "speaker_label": "Alice",
    }
    response = client.post("/", json=payload, headers={"X-Agent-Profile": "general"})
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "hello"

    history = client.app.state.session_service.get_history("s1")
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "agent"
    assert "timestamp" in history[0]
    assert "created_at" in history[0]


def test_receive_segment_with_llm(client: TestClient) -> None:
    llm = client.app.state.llm_service
    llm.client = object()  # truthy sentinel
    llm.build_context = lambda **kwargs: []  # type: ignore[assignment]
    llm.run_llm = AsyncMock(return_value=("hi there", "thinking", None))
    client.app.state.memory_service.get_summary = AsyncMock(return_value=None)
    client.app.state.memory_service.get_undreamed_turns = AsyncMock(return_value=("", None))
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    payload = {
        "session_id": "s2",
        "transcript": {"text": "hello"},
        "speaker_id": "u2",
        "speaker_label": "Bob",
    }
    response = client.post("/", json=payload, headers={"X-Agent-Profile": "general"})
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "hi there"
    assert data["thinking"] == "thinking"


def test_close_session(client: TestClient) -> None:
    session_service = client.app.state.session_service
    session_service.summarize_and_close = AsyncMock()

    response = client.post(
        "/close",
        json={
            "session_id": "s1",
            "transcript": {"text": ""},
            "speaker_id": "u1",
            "speaker_label": "Alice",
        },
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    session_service.summarize_and_close.assert_awaited_once_with("s1")


def test_receive_segment_model_validation(client: TestClient) -> None:
    response = client.post("/", json={"session_id": "s1"})
    assert response.status_code == 422
