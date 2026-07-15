"""Shared test fixtures."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import AsyncOpenAI

from clients import HttpClient
from config import AgentProfile, ProfileRepository
from embed import EmbedService
from llm import LLMService, OpenAIProvider
from memory import MemoryService
from pipeline import PipelineService
from sessions import SessionService
from tools import ToolService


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
def mock_client() -> MagicMock:
    client = MagicMock(spec=AsyncOpenAI)
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock()
    return client


@pytest.fixture
def mock_http_client() -> HttpClient:
    client = HttpClient()
    client._client = MagicMock()
    client.post = AsyncMock()
    client.get = AsyncMock()
    return client


@pytest.fixture
def mock_embed_service() -> EmbedService:
    service = EmbedService(
        http_client=MagicMock(),
        ollama_url="http://ollama",
        embed_model="nomic",
        cache_size=128,
    )
    service.embed_text = AsyncMock(return_value=[0.1, 0.2, 0.3])
    service.embed_conversation_turns = AsyncMock()
    return service


@pytest.fixture
def memory_service(mock_http_client: HttpClient, mock_embed_service: EmbedService) -> MemoryService:
    return MemoryService(
        http_client=mock_http_client,
        embed_service=mock_embed_service,
        ai_memory_url="http://memory",
    )


@pytest.fixture
def pipeline_service(mock_http_client: HttpClient) -> PipelineService:
    return PipelineService(
        http_client=mock_http_client,
        pipeline_url="http://pipeline",
    )


@pytest.fixture
def tool_service(memory_service: MemoryService, pipeline_service: PipelineService) -> ToolService:
    return ToolService(memory_service=memory_service, pipeline_service=pipeline_service)


@pytest.fixture
def mock_profile_repo(sample_profile: AgentProfile) -> ProfileRepository:
    repo = MagicMock(spec=ProfileRepository)
    repo.get_profile.return_value = sample_profile
    return repo


@pytest.fixture
def mock_ollama_client() -> MagicMock:
    client = MagicMock()
    client.chat = AsyncMock()
    return client


@pytest.fixture
def llm_service(mock_profile_repo: ProfileRepository, tool_service: ToolService) -> LLMService:
    return OpenAIProvider(
        profile_repo=mock_profile_repo,
        tool_service=tool_service,
        base_url="",
    )


@pytest.fixture
def session_service(
    llm_service: LLMService,
    memory_service: MemoryService,
    profile_repo: ProfileRepository,
) -> SessionService:
    return SessionService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=profile_repo,
        timeout=1,
    )
