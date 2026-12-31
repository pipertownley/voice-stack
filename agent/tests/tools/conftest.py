import pytest
from pydantic_ai import RunContext

from config import AgentProfile
from tools import RunDeps


@pytest.fixture
def deps(tool_service, sample_profile: AgentProfile) -> RunDeps:
    return RunDeps(tools=tool_service, profile=sample_profile, speaker_id="spk-1", speaker_label="User")


@pytest.fixture
def ctx(deps: RunDeps) -> RunContext[RunDeps]:
    return RunContext(deps=deps, model=None, usage=None)
