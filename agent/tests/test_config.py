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
