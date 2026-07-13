"""Tests for configuration and profile loading."""

from config import AgentProfile, ProfileRepository, RuntimeConfig


def test_runtime_config_defaults() -> None:
    cfg = RuntimeConfig.from_env()
    assert isinstance(cfg.thinking_enabled, bool)
    assert isinstance(cfg.reasoning_effort, str)


def test_agent_profile_defaults() -> None:
    cfg = RuntimeConfig(thinking_enabled=False, reasoning_effort="low")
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
        default_thinking=cfg.thinking_enabled,
        default_reasoning_effort=cfg.reasoning_effort,
    )
    assert profile.id == "test"
    assert profile.voice == "alloy"
    assert profile.model == "gpt-4o-mini"
    assert profile.temperature == 0.7
    assert profile.max_tokens == 256
    assert profile.thinking is False
    assert profile.reasoning_effort == "low"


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
