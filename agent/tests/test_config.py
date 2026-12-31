"""Tests for configuration and profile loading."""

import pytest

from config import AgentProfile, ProfileRepository


def test_agent_profile_defaults() -> None:
    profile = AgentProfile.from_dict(
        id="test",
        prompt="hello",
        data={
            "name": "Test",
            "description": "A test profile",
        },
        default_voice="alloy",
        default_model="gpt-4o-mini",
        default_temperature=0.7,
        default_max_tokens=256,
        default_thinking=False,
        default_reasoning_effort="low",
    )
    assert profile.id == "test"
    assert profile.voice == "alloy"
    assert profile.model == "gpt-4o-mini"
    assert profile.temperature == 0.7
    assert profile.max_tokens == 256
    assert profile.thinking is False
    assert profile.reasoning_effort == "low"


def test_agent_profile_thinking_true_without_reasoning_effort_raises() -> None:
    with pytest.raises(ValueError, match="reasoning_effort"):
        AgentProfile.from_dict(
            id="test",
            prompt="hello",
            data={"name": "Test", "description": "A test profile", "thinking": True},
            default_voice=None,
            default_model="gpt-4o-mini",
            default_temperature=None,
            default_max_tokens=None,
            default_thinking=False,
            default_reasoning_effort=None,
        )


def test_profile_repository_loads_agents(tmp_path) -> None:
    repo = ProfileRepository("agents")
    repo.load()
    assert "general" in repo.profiles
    assert repo.default_profile_id
    profile = repo.get_profile()
    assert isinstance(profile, AgentProfile)


def test_profile_repository_unknown_returns_default() -> None:
    repo = ProfileRepository("agents")
    repo.load()
    default = repo.get_profile()
    assert repo.get_profile("does-not-exist") is default


def _write_agents_dir(tmp_path, root_yaml: str, agent_yamls: dict[str, str]) -> str:
    (tmp_path / "agents.yaml").write_text(root_yaml, encoding="utf-8")
    for name, content in agent_yamls.items():
        agent_dir = tmp_path / name
        agent_dir.mkdir()
        (agent_dir / "agent.yaml").write_text(content, encoding="utf-8")
        (agent_dir / "AGENT.md").write_text("prompt", encoding="utf-8")
    return str(tmp_path)


def test_stream_defaults_true_when_unset(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\n",
        {"a": "name: A\ndescription: d\n"},
    )
    repo = ProfileRepository(path)
    repo.load()
    assert repo.get_profile("a").stream is True


def test_global_stream_false_applies_to_all(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\nstream: false\n",
        {"a": "name: A\ndescription: d\n", "b": "name: B\ndescription: d\n"},
    )
    repo = ProfileRepository(path)
    repo.load()
    assert repo.get_profile("a").stream is False
    assert repo.get_profile("b").stream is False


def test_agent_stream_overrides_global(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\nstream: false\n",
        {
            "a": "name: A\ndescription: d\nstream: true\n",
            "b": "name: B\ndescription: d\n",
        },
    )
    repo = ProfileRepository(path)
    repo.load()
    assert repo.get_profile("a").stream is True
    assert repo.get_profile("b").stream is False


def test_agent_stream_false_overrides_global_true(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\nstream: true\n",
        {
            "a": "name: A\ndescription: d\nstream: false\n",
            "b": "name: B\ndescription: d\n",
        },
    )
    repo = ProfileRepository(path)
    repo.load()
    assert repo.get_profile("a").stream is False
    assert repo.get_profile("b").stream is True


def test_thinking_defaults_false_when_unset(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\n",
        {"a": "name: A\ndescription: d\n"},
    )
    repo = ProfileRepository(path)
    repo.load()
    assert repo.get_profile("a").thinking is False


def test_global_thinking_applies_to_profile_without_own_value(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\nthinking: true\nreasoning_effort: high\n",
        {"a": "name: A\ndescription: d\n", "b": "name: B\ndescription: d\nthinking: false\n"},
    )
    repo = ProfileRepository(path)
    repo.load()
    assert repo.get_profile("a").thinking is True
    assert repo.get_profile("a").reasoning_effort == "high"
    assert repo.get_profile("b").thinking is False


def test_profile_thinking_overrides_global(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\n",
        {"a": "name: A\ndescription: d\nthinking: true\nreasoning_effort: max\n"},
    )
    repo = ProfileRepository(path)
    repo.load()
    profile = repo.get_profile("a")
    assert profile.thinking is True
    assert profile.reasoning_effort == "max"


def test_global_thinking_true_without_reasoning_effort_raises(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\nthinking: true\n",
        {"a": "name: A\ndescription: d\n"},
    )
    repo = ProfileRepository(path)
    with pytest.raises(ValueError, match="reasoning_effort"):
        repo.load()


def test_profile_thinking_true_without_reasoning_effort_raises(tmp_path) -> None:
    path = _write_agents_dir(
        tmp_path,
        "default_profile: a\n",
        {"a": "name: A\ndescription: d\nthinking: true\n"},
    )
    repo = ProfileRepository(path)
    with pytest.raises(ValueError, match="reasoning_effort"):
        repo.load()


def profile_with_memory(data):
    return AgentProfile.from_dict(
        id="memory-profile",
        prompt="hello",
        data={"name": "Memory", "description": "d", "memory": data},
        default_voice=None,
        default_model="test-model",
        default_temperature=None,
        default_max_tokens=None,
        default_thinking=False,
        default_reasoning_effort=None,
    )


def test_sqlite_harness_memory_is_opt_in():
    assert profile_with_memory(None).memory is None

    profile = profile_with_memory({"backend": "sqlite", "database": "/data/agent-memory/test.db"})
    assert profile.memory.backend == "sqlite"
    assert profile.memory.database == "/data/agent-memory/test.db"


@pytest.mark.parametrize(
    "data, message",
    [
        ({"backend": "postgres", "database": "memory.db"}, "unsupported memory backend"),
        ({"backend": "sqlite"}, "memory.database"),
        ({"backend": "sqlite", "database": "memory.db", "inject_memory": True}, "inject_memory"),
        (["sqlite"], "memory must be a mapping"),
    ],
)
def test_invalid_harness_memory_config_is_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        profile_with_memory(data)
