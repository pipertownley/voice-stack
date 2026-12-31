"""Tests for FastAPI routes in api.py."""

import json
import os
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock

import pytest

os.environ.setdefault("LLM_URL", "")
os.environ.setdefault("LLM_API_KEY", "")

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from api import create_app


def write_profile(config_path, profile_id, extra_config=""):
    profile_path = config_path / profile_id
    profile_path.mkdir()
    (profile_path / "agent.yaml").write_text(
        f"name: {profile_id}\ndescription: Test profile\n{extra_config}",
        encoding="utf-8",
    )
    (profile_path / "AGENT.md").write_text("You are a test agent.", encoding="utf-8")


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@dataclass
class Capture:
    """What the model was actually handed, per request."""

    messages: list[Any] = field(default_factory=list)
    info: list[AgentInfo] = field(default_factory=list)

    @property
    def sent(self) -> str:
        return json.dumps(self.messages, default=str)


def install_model(client: TestClient, reply="hi there", parts=None, stream=None) -> Capture:
    """Route the agent at a scripted model and record what reaches it."""
    captured = Capture()

    async def fn(messages, info: AgentInfo) -> ModelResponse:
        captured.messages.extend(messages)
        captured.info.append(info)
        return ModelResponse(parts=parts or [TextPart(reply)])

    async def stream_fn(messages, info: AgentInfo):
        captured.messages.extend(messages)
        captured.info.append(info)
        for chunk in stream:
            yield chunk

    model = FunctionModel(stream_function=stream_fn) if stream else FunctionModel(fn)
    client.app.state.model_factory.model_for = lambda name: model
    client.app.state.memory_service.save_conversation_turns = AsyncMock()
    return captured


def disable_model(client: TestClient) -> None:
    client.app.state.model_factory.model_for = lambda name: None
    client.app.state.memory_service.save_conversation_turns = AsyncMock()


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
    """The override must win for the turn and leave the stored profile alone.

    Asserted on the settings that actually reached the model, not on a profile
    object: reasoning only happens if reasoning_effort and the thinking body
    make it onto the wire."""
    captured = install_model(client)
    stored_before = client.app.state.profile_repo.get_profile("general").thinking

    response = client.post(
        "/",
        json={
            "session_id": "s2b",
            "transcript": {"text": "hello"},
            "speaker_id": "u2b",
            "speaker_label": "Bob",
        },
        headers={
            "X-Agent-Profile": "general",
            "X-Thinking-Enabled": "true",
            "X-Reasoning-Effort": "max",
        },
    )

    assert response.status_code == 200
    settings = captured.info[0].model_settings
    assert settings["openai_reasoning_effort"] == "max"
    assert settings["extra_body"] == {"thinking": {"type": "enabled"}}
    assert client.app.state.profile_repo.get_profile("general").thinking is stored_before


def test_receive_segment_thinking_header_disable_only(client: TestClient) -> None:
    captured = install_model(client)

    response = client.post(
        "/",
        json={
            "session_id": "s2c",
            "transcript": {"text": "hello"},
            "speaker_id": "u2c",
            "speaker_label": "Bob",
        },
        headers={"X-Agent-Profile": "general", "X-Thinking-Enabled": "false"},
    )

    assert response.status_code == 200
    settings = captured.info[0].model_settings
    assert settings["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "openai_reasoning_effort" not in settings


def test_receive_segment_fallback(client: TestClient) -> None:
    disable_model(client)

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

    Nothing is stubbed between the route and the model here, so injection
    through any path shows up in what the model is sent.

    If this fails, someone re-added proactive context. That is a design
    reversal to argue for on purpose, not a gap to quietly fill.
    """
    captured = install_model(client)

    memory = client.app.state.memory_service
    stored_fact = "works_as: senior site reliability engineer"
    memory.get_context = AsyncMock(
        return_value=f"The speaker's name is Piper.\n{stored_fact}"
    )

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
    sent = captured.sent + (captured.info[0].instructions or "")
    assert stored_fact not in sent
    assert "Piper" in sent, "sanity: the speaker label really does ride the turn"


def test_receive_segment_with_llm(client: TestClient) -> None:
    from pydantic_ai.messages import ThinkingPart

    install_model(client, parts=[ThinkingPart("thinking"), TextPart("hi there")])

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
    install_model(client, stream=["hi ", "there"])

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
    install_model(client, reply="plain answer")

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
    disable_model(client)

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


def test_receive_segment_model_validation(client: TestClient) -> None:
    response = client.post("/", json={"session_id": "s1"})
    assert response.status_code == 422


@pytest.mark.parametrize("session_id", ["", "session:phase", "a/b", "x" * 201])
def test_memory_profile_accepts_existing_http_session_ids(tmp_path, monkeypatch, session_id):
    monkeypatch.setattr("api.AGENTS_CONFIG_PATH", tmp_path)
    (tmp_path / "agents.yaml").write_text("default_profile: general\n", encoding="utf-8")
    write_profile(
        tmp_path, "general",
        f"memory:\n  backend: sqlite\n  database: {tmp_path / 'test.db'}\n",
    )

    with TestClient(create_app()) as client:
        install_model(client, reply="turn completed")
        response = client.post(
            "/", json={"session_id": session_id, "speaker_id": "", "transcript": {"text": "hello"}}
        )

    assert response.status_code == 200
    assert response.json()["text"] == "turn completed"


def test_requests_use_the_capabilities_of_the_selected_profile(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("api.AGENTS_CONFIG_PATH", tmp_path)
    (tmp_path / "agents.yaml").write_text("default_profile: general\n", encoding="utf-8")
    write_profile(tmp_path, "general", "allowed_tools: []\n")
    write_profile(tmp_path, "skilled", "allowed_tools: []\nallowed_skills: [probe-guide]\n")
    skill_path = tmp_path / "_skills" / "probe-guide"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text(
        "---\nname: probe-guide\ndescription: Use for probe requests.\n---\nReply hello.\n",
        encoding="utf-8",
    )

    with TestClient(create_app()) as client:
        captured = install_model(client)
        for profile_id in ("general", "skilled", "general"):
            response = client.post(
                "/",
                json={
                    "session_id": f"registry-{profile_id}",
                    "speaker_id": "registry-speaker",
                    "transcript": {"text": "hello"},
                },
                headers={"X-Agent-Profile": profile_id},
            )
            assert response.status_code == 200

    assert [{tool.name for tool in info.function_tools} for info in captured.info] == [
        set(), {"load_capability"}, set()
    ]
