"""Tests for FastAPI routes in api.py."""

import json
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


def test_receive_segment_thinking_header_overrides_profile(client: TestClient) -> None:
    llm = client.app.state.llm_service
    llm.client = object()  # truthy sentinel
    llm.build_messages = lambda **kwargs: []  # type: ignore[assignment]
    llm.run_llm = AsyncMock(return_value=("hi there", "thinking", None))
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    # Whatever the deployment config says today, the override must win for
    # the turn and leave the stored profile exactly as it was.
    stored_before = client.app.state.profile_repo.get_profile("general").thinking

    payload = {
        "session_id": "s2b",
        "transcript": {"text": "hello"},
        "speaker_id": "u2b",
        "speaker_label": "Bob",
    }
    response = client.post(
        "/",
        json=payload,
        headers={
            "X-Agent-Profile": "general",
            "X-Thinking-Enabled": "true",
            "X-Reasoning-Effort": "max",
        },
    )
    assert response.status_code == 200
    used_profile = llm.run_llm.call_args.kwargs["profile"]
    assert used_profile.thinking is True
    assert used_profile.reasoning_effort == "max"

    # the stored profile itself is untouched by the per-turn override
    assert client.app.state.profile_repo.get_profile("general").thinking is stored_before


def test_receive_segment_thinking_header_disable_only(client: TestClient) -> None:
    llm = client.app.state.llm_service
    llm.client = object()
    llm.build_messages = lambda **kwargs: []  # type: ignore[assignment]
    llm.run_llm = AsyncMock(return_value=("hi there", None, None))
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    profile = client.app.state.profile_repo.get_profile("general")
    original_effort = profile.reasoning_effort
    payload = {
        "session_id": "s2c",
        "transcript": {"text": "hello"},
        "speaker_id": "u2c",
        "speaker_label": "Bob",
    }
    response = client.post(
        "/",
        json=payload,
        headers={"X-Agent-Profile": "general", "X-Thinking-Enabled": "false"},
    )
    assert response.status_code == 200
    used_profile = llm.run_llm.call_args.kwargs["profile"]
    assert used_profile.thinking is False
    assert used_profile.reasoning_effort == original_effort


def test_receive_segment_fallback(client: TestClient) -> None:
    client.app.state.llm_service.client = None
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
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


def test_turn_never_injects_speaker_memory(client: TestClient) -> None:
    """A turn assembles no stored memory into the prompt. Ever.

    c9d09bb deliberately removed the auto-injected context blob: memory is
    on demand, and the model reaches facts only by calling
    recall_about_speaker. That decision lived in a commit message, which
    cannot fail, and an absence is invisible on inspection — a future
    session would read "assemble the context" and see nothing telling it
    the omission was the point.

    Note build_messages is NOT stubbed here: this drives the real assembler
    so injection through any path shows up in what the model is sent.

    If this fails, someone re-added proactive context. That is a design
    reversal to argue for on purpose, not a gap to quietly fill.
    """
    llm = client.app.state.llm_service
    llm.client = object()  # truthy sentinel
    llm.run_llm = AsyncMock(return_value=("hi there", None, None))

    memory = client.app.state.memory_service
    stored_fact = "works_as: senior site reliability engineer"
    memory.get_context = AsyncMock(
        return_value=f"The speaker's name is Piper.\n{stored_fact}"
    )
    memory.save_conversation_turns = AsyncMock()

    response = client.post(
        "/",
        json={
            "session_id": "s-no-inject",
            "transcript": {"text": "hello"},
            "speaker_id": "u-no-inject",
            "speaker_label": "Piper",
        },
        headers={"X-Agent-Profile": "general"},
    )
    assert response.status_code == 200

    # The request path must not even ask for memory.
    memory.get_context.assert_not_awaited()

    # And nothing resembling a stored fact reached the model.
    sent = json.dumps(llm.run_llm.call_args.kwargs["messages"])
    assert stored_fact not in sent
    assert "Piper" in sent, "sanity: the speaker label really does ride the turn"


def test_receive_segment_with_llm(client: TestClient) -> None:
    llm = client.app.state.llm_service
    llm.client = object()  # truthy sentinel
    llm.build_messages = lambda **kwargs: []  # type: ignore[assignment]
    llm.run_llm = AsyncMock(return_value=("hi there", "thinking", None))
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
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


def test_receive_segment_ndjson_streams_events(client: TestClient) -> None:
    llm = client.app.state.llm_service
    llm.client = object()  # truthy sentinel
    llm.build_messages = lambda **kwargs: []  # type: ignore[assignment]

    async def fake_stream(**kwargs):
        yield {"type": "delta", "text": "hi "}
        yield {"type": "delta", "text": "there"}
        yield {"type": "final", "text": "hi there", "thinking": None, "tool_calls": None}

    llm.run_llm_stream = fake_stream  # type: ignore[assignment]
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    payload = {
        "session_id": "s3",
        "transcript": {"text": "hello"},
        "speaker_id": "u3",
        "speaker_label": "Cara",
    }
    response = client.post(
        "/",
        json=payload,
        headers={"X-Agent-Profile": "general", "Accept": "application/x-ndjson"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.strip().splitlines()]
    assert [e["type"] for e in events] == ["delta", "delta", "final"]
    assert events[-1]["text"] == "hi there"

    # turn was recorded with the streamed text
    history = client.app.state.session_service.get_history("s3")
    assert len(history) == 2
    assert history[1]["role"] == "agent"
    assert history[1]["text"] == "hi there"


def test_receive_segment_ndjson_respects_profile_stream_false(client: TestClient) -> None:
    llm = client.app.state.llm_service
    llm.client = object()
    llm.build_messages = lambda **kwargs: []  # type: ignore[assignment]
    llm.run_llm = AsyncMock(return_value=("plain answer", None, None))
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    profile = client.app.state.profile_repo.get_profile("general")
    original = profile.stream
    profile.stream = False
    try:
        response = client.post(
            "/",
            json={
                "session_id": "s4",
                "transcript": {"text": "hello"},
                "speaker_id": "u4",
                "speaker_label": "Dee",
            },
            headers={"X-Agent-Profile": "general", "Accept": "application/x-ndjson"},
        )
    finally:
        profile.stream = original

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["text"] == "plain answer"


def test_receive_segment_ndjson_echo_when_no_llm(client: TestClient) -> None:
    client.app.state.llm_service.client = None
    client.app.state.memory_service.get_context = AsyncMock(return_value="")
    client.app.state.memory_service.save_conversation_turns = AsyncMock()

    response = client.post(
        "/",
        json={
            "session_id": "s5",
            "transcript": {"text": "echo me"},
            "speaker_id": "u5",
            "speaker_label": "Eve",
        },
        headers={"X-Agent-Profile": "general", "Accept": "application/x-ndjson"},
    )
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.strip().splitlines()]
    assert [e["type"] for e in events] == ["delta", "final"]
    assert events[0]["text"] == "echo me"
    assert events[1]["text"] == "echo me"


def test_close_session(client: TestClient) -> None:
    session_service = client.app.state.session_service
    session_service.close_session = AsyncMock()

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
    session_service.close_session.assert_awaited_once_with("s1")


def test_receive_segment_model_validation(client: TestClient) -> None:
    response = client.post("/", json={"session_id": "s1"})
    assert response.status_code == 422
