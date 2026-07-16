"""Tests for PipelineService."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from pipeline import PipelineService
from tool_results import is_tool_error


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

    assert result == "speaker named: Alice"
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

    assert "merged into canonical-uuid" in result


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
