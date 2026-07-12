"""Tests for DreamingService."""

from unittest.mock import AsyncMock

import pytest

from dreaming import DreamingService
from llm import CompletionResult


@pytest.mark.asyncio
async def test_dream_speaker_passes_watermark(
    llm_service, memory_service, mock_profile_repo, sample_profile
) -> None:
    memory_service.get_undreamed_turns = AsyncMock(
        return_value=("turn text", "2025-01-01T10:00:00Z")
    )
    memory_service.upsert_summary = AsyncMock(return_value=True)
    llm_service._complete = AsyncMock(
        return_value=CompletionResult(
            text="summary text", thinking=None, tool_calls=None, raw_message=None
        )
    )

    dreaming = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=mock_profile_repo,
        interval_secs=300,
        retention_days=30,
    )

    await dreaming._dream_speaker(
        "spk-1", {"summary": None, "dreamed_up_to": None}, sample_profile
    )

    memory_service.upsert_summary.assert_awaited_once_with(
        "spk-1", "summary text", dreamed_up_to="2025-01-01T10:00:00Z"
    )


@pytest.mark.asyncio
async def test_dream_speaker_reads_all_turns_without_after(
    llm_service, memory_service, mock_profile_repo, sample_profile
) -> None:
    memory_service.get_undreamed_turns = AsyncMock(
        return_value=("turn text", "2025-01-01T10:00:00Z")
    )
    memory_service.upsert_summary = AsyncMock(return_value=True)
    llm_service._complete = AsyncMock(
        return_value=CompletionResult(
            text="summary text", thinking=None, tool_calls=None, raw_message=None
        )
    )

    dreaming = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=mock_profile_repo,
        interval_secs=300,
        retention_days=30,
    )

    await dreaming._dream_speaker(
        "spk-1", {"summary": None, "dreamed_up_to": "2024-01-01T00:00:00Z"}, sample_profile
    )

    call = memory_service.get_undreamed_turns.call_args
    assert call.args[0] == "spk-1"
    assert call.kwargs.get("after") is None
    assert call.kwargs.get("limit") == 10000


@pytest.mark.asyncio
async def test_dream_speaker_returns_early_when_no_turns(
    llm_service, memory_service, mock_profile_repo, sample_profile
) -> None:
    memory_service.get_undreamed_turns = AsyncMock(return_value=("", None))
    memory_service.upsert_summary = AsyncMock(return_value=True)
    llm_service._complete = AsyncMock()

    dreaming = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=mock_profile_repo,
        interval_secs=300,
        retention_days=30,
    )

    await dreaming._dream_speaker(
        "spk-1", {"summary": None, "dreamed_up_to": None}, sample_profile
    )

    llm_service._complete.assert_not_awaited()
    memory_service.upsert_summary.assert_not_awaited()


@pytest.mark.asyncio
async def test_dream_speaker_does_not_prune(
    llm_service, memory_service, mock_profile_repo, sample_profile
) -> None:
    memory_service.prune_old_turns = AsyncMock(return_value=True)
    memory_service.get_undreamed_turns = AsyncMock(
        return_value=("turn text", "2025-01-01T10:00:00Z")
    )
    memory_service.upsert_summary = AsyncMock(return_value=True)
    llm_service._complete = AsyncMock(
        return_value=CompletionResult(
            text="summary text", thinking=None, tool_calls=None, raw_message=None
        )
    )

    dreaming = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=mock_profile_repo,
        interval_secs=300,
        retention_days=30,
    )

    await dreaming._dream_speaker(
        "spk-1", {"summary": None, "dreamed_up_to": None}, sample_profile
    )

    memory_service.prune_old_turns.assert_not_awaited()


@pytest.mark.asyncio
async def test_dream_iterates_dreamable_speakers(
    llm_service, memory_service, mock_profile_repo, sample_profile
) -> None:
    memory_service.prune_old_turns = AsyncMock(return_value=True)
    memory_service.get_dreamable_speakers = AsyncMock(
        return_value=[
            {"speaker_id": "spk-1", "summary": None, "dreamed_up_to": None},
            {"speaker_id": "spk-2", "summary": "existing", "dreamed_up_to": "2024-01-01T00:00:00Z"},
        ]
    )
    memory_service.get_undreamed_turns = AsyncMock(
        return_value=("turn text", "2025-01-01T10:00:00Z")
    )
    memory_service.upsert_summary = AsyncMock(return_value=True)
    llm_service._complete = AsyncMock(
        return_value=CompletionResult(
            text="summary text", thinking=None, tool_calls=None, raw_message=None
        )
    )

    dreaming = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=mock_profile_repo,
        interval_secs=300,
        retention_days=30,
    )

    await dreaming.dream()

    assert memory_service.upsert_summary.await_count == 2
    memory_service.upsert_summary.assert_any_await(
        "spk-1", "summary text", dreamed_up_to="2025-01-01T10:00:00Z"
    )
    memory_service.upsert_summary.assert_any_await(
        "spk-2", "summary text", dreamed_up_to="2025-01-01T10:00:00Z"
    )


@pytest.mark.asyncio
async def test_dream_prunes_before_dreaming(
    llm_service, memory_service, mock_profile_repo, sample_profile
) -> None:
    call_order = []
    memory_service.prune_old_turns = AsyncMock(side_effect=lambda *a, **k: call_order.append("prune"))
    memory_service.get_dreamable_speakers = AsyncMock(side_effect=lambda: call_order.append("dreamable"))

    dreaming = DreamingService(
        llm_service=llm_service,
        memory_service=memory_service,
        profile_repo=mock_profile_repo,
        interval_secs=300,
        retention_days=30,
    )

    await dreaming.dream()

    assert call_order == ["prune", "dreamable"]
