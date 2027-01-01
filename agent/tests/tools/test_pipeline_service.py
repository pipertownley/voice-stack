"""Tests for PipelineService."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from tool_results import is_tool_error
from tools.set_speaker_name import PipelineService


@pytest.fixture
def pipeline_service(mock_http_client) -> PipelineService:
    return PipelineService(
        http_client=mock_http_client,
        pipeline_url="http://pipeline",
    )


@pytest.mark.asyncio
async def test_set_speaker_name_hits_set_label(pipeline_service, mock_http_client) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"speaker_id": "spk-1", "merged": False}
    mock_http_client.post = AsyncMock(return_value=mock_response)

    result = await pipeline_service.set_speaker_name("Alice", "spk-1")

    # Model-facing text confirms the name; the merge state rides in meta.
    assert result.text == "speaker named: Alice"
    assert result.meta == {"merged": False, "canonical_id": "spk-1"}
    mock_http_client.post.assert_awaited_once_with(
        "http://pipeline/speakers/set-label",
        json={"speaker_id": "spk-1", "label": "Alice"},
    )


@pytest.mark.asyncio
async def test_set_speaker_name_merge(pipeline_service, mock_http_client) -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"speaker_id": "canonical-uuid", "merged": True}
    mock_http_client.post = AsyncMock(return_value=mock_response)

    result = await pipeline_service.set_speaker_name("Alice", "spk-1")

    # The canonical id is structured metadata, never scraped from the prose the
    # model reads. The model-facing text does not mention the merge at all.
    assert result.meta == {"merged": True, "canonical_id": "canonical-uuid"}
    assert "canonical-uuid" not in result.text


@pytest.mark.asyncio
async def test_set_speaker_name_no_id(pipeline_service) -> None:
    result = await pipeline_service.set_speaker_name("Alice", None)
    assert result == "no speaker to name"


@pytest.mark.asyncio
async def test_set_speaker_name_failure(pipeline_service, mock_http_client) -> None:
    mock_http_client.post = AsyncMock(side_effect=RuntimeError("down"))

    result = await pipeline_service.set_speaker_name("Alice", "spk-1")

    # Marked, not merely worded — see tests/test_tool_errors.py for why.
    assert is_tool_error(result)
    assert "down" not in result, "exception detail belongs in the log, not the model's mouth"
