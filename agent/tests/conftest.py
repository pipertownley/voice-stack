"""Shared test fixtures."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from clients import HttpClient
from config import AgentProfile, ProfileRepository
from llm import AgentRegistry, create_agent
from sessions import SessionService
from tools import RunDeps, ToolService
from tools.get_weather import WeatherService
from tools.manage_notes import NotesService
from tools.memory import MemoryToolService
from tools.set_speaker_name import PipelineService
from tools.web import WebService


@pytest.fixture
def profile_repo() -> ProfileRepository:
    repo = ProfileRepository("agents")
    repo.load()
    return repo


@pytest.fixture
def sample_profile() -> AgentProfile:
    """A fully explicit profile. Never loaded from the real agents/ config —
    behavior tests must not change meaning when deployment settings change."""
    return AgentProfile(
        id="general",
        name="General",
        description="Hermetic test profile",
        prompt="You are a test agent.",
        is_default=True,
        voice="general",
        model="test-model",
        temperature=0.7,
        max_tokens=None,
        thinking=False,
        reasoning_effort=None,
        allowed_tools=None,
    )


@pytest.fixture
def mock_http_client() -> HttpClient:
    client = HttpClient()
    client._client = MagicMock()
    client.post = AsyncMock()
    client.get = AsyncMock()
    return client


@pytest.fixture
def memory_service(mock_http_client: HttpClient) -> MemoryToolService:
    return MemoryToolService(
        http_client=mock_http_client,
        memory_url="http://memory",
    )


@pytest.fixture
def pipeline_service(mock_http_client: HttpClient) -> PipelineService:
    return PipelineService(
        http_client=mock_http_client,
        pipeline_url="http://pipeline",
    )


@pytest.fixture
def tool_service(memory_service: MemoryToolService, pipeline_service: PipelineService, tmp_path) -> ToolService:
    return ToolService(
        memory_service=memory_service,
        pipeline_service=pipeline_service,
        web_service=WebService(),
        notes_service=NotesService(tmp_path / "notes"),
        weather_service=WeatherService(mock_http_client),
    )


@pytest.fixture
def mock_profile_repo(sample_profile: AgentProfile) -> ProfileRepository:
    repo = MagicMock(spec=ProfileRepository)
    repo.get_profile.return_value = sample_profile
    return repo


@pytest.fixture
def session_service() -> SessionService:
    return SessionService(timeout=1)


@pytest.fixture
def agent():
    return create_agent()


@pytest.fixture
async def agent_registry(profile_repo: ProfileRepository):
    registry = AgentRegistry(profile_repo, "agents")
    await registry.start()
    yield registry
    await registry.close()


@pytest.fixture
def run_deps(tool_service: ToolService, sample_profile: AgentProfile) -> RunDeps:
    return RunDeps(
        tools=tool_service,
        profile=sample_profile,
        speaker_id="spk1",
        speaker_label="User",
    )
