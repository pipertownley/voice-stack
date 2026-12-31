from unittest.mock import MagicMock

import pytest

from config import AgentProfile, ProfileRepository
from llm.registry import AgentRegistry


def repo_for(*profiles: AgentProfile) -> ProfileRepository:
    repo = MagicMock(spec=ProfileRepository)
    repo.profiles = {profile.id: profile for profile in profiles}
    return repo


async def test_agents_are_cached_per_profile(agent_registry, profile_repo):
    general = agent_registry.get_agent("general")
    spanish = agent_registry.get_agent("spanish_tutor")

    assert agent_registry.get_agent("general") is general
    assert general is not spanish
    assert set(agent_registry.agents) == set(profile_repo.profiles)
    assert all(agent.name for agent in agent_registry.agents.values())


async def test_unknown_mcp_names_profile_and_server(tmp_path, sample_profile):
    sample_profile.allowed_mcps = ["missing_server"]
    registry = AgentRegistry(repo_for(sample_profile), tmp_path, mcp_toolsets={})

    with pytest.raises(ValueError, match="general.*missing_server"):
        await registry.start()


@pytest.mark.parametrize("key", ["Upper", "1server", "bad-key", ""])
async def test_mcp_server_keys_are_validated(tmp_path, sample_profile, key):
    registry = AgentRegistry(repo_for(sample_profile), tmp_path, mcp_toolsets={key: MagicMock()})

    with pytest.raises(ValueError, match="invalid MCP server key"):
        await registry.start()
