"""Tests for sessions.SessionService."""

from unittest.mock import AsyncMock

import pytest

from sessions import SessionService


@pytest.mark.asyncio
async def test_add_turn_and_get_history(session_service: SessionService) -> None:
    session_service.add_turn("s1", {"role": "user", "text": "hi"})
    session_service.add_turn("s1", {"role": "agent", "text": "hello"})

    history = session_service.get_history("s1")
    assert len(history) == 2
    assert history[0]["text"] == "hi"
    assert history[1]["text"] == "hello"


@pytest.mark.asyncio
async def test_get_history_unknown_session(session_service: SessionService) -> None:
    assert session_service.get_history("missing") == []


@pytest.mark.asyncio
async def test_summarize_and_close(
    session_service: SessionService,
    sample_profile,
) -> None:
    session_service.add_turn(
        "s1",
        {
            "role": "user",
            "text": "I like pizza",
            "speaker": "Alice",
            "speaker_id": "alice-1",
        },
    )
    session_service.add_turn(
        "s1",
        {"role": "agent", "text": "noted", "speaker_id": "__agent__"},
    )

    session_service.memory.save_conversation_turns = AsyncMock()
    session_service.llm.run_llm = AsyncMock(return_value=("summary", None, None))

    await session_service.summarize_and_close("s1")

    session_service.memory.save_conversation_turns.assert_awaited_once()
    call_args = session_service.memory.save_conversation_turns.await_args
    assert call_args is not None
    saved_turns = call_args.args[0]
    assert len(saved_turns) == 2
    assert session_service.llm.run_llm.await_count == 2
    assert session_service.get_history("s1") == []


@pytest.mark.asyncio
async def test_summarize_and_close_too_few_turns(session_service: SessionService) -> None:
    session_service.add_turn("s1", {"role": "user", "text": "hi"})
    session_service.memory.save_conversation_turns = AsyncMock()
    await session_service.summarize_and_close("s1")
    session_service.memory.save_conversation_turns.assert_not_awaited()


@pytest.mark.asyncio
async def test_schedule_idle_cleanup_replaces_timer(session_service: SessionService) -> None:
    import asyncio

    session_service.timeout = 3600  # long enough that it won't fire
    session_service.summarize_and_close = AsyncMock()

    session_service.schedule_idle_cleanup("s1")
    first_task = session_service.session_timers["s1"]
    assert not first_task.done()

    session_service.schedule_idle_cleanup("s1")
    second_task = session_service.session_timers["s1"]
    await asyncio.sleep(0)
    assert first_task.cancelled()
    assert not second_task.done()

    second_task.cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_reassign_speaker(session_service: SessionService) -> None:
    session_service.add_turn(
        "s1",
        {"role": "user", "text": "hi", "speaker": "Alice", "speaker_id": "old-id"},
    )
    session_service.add_turn(
        "s1",
        {"role": "agent", "text": "hello"},
    )
    session_service.add_turn(
        "s1",
        {"role": "user", "text": "how are you", "speaker": "Alice", "speaker_id": "old-id"},
    )

    session_service.reassign_speaker("s1", "old-id", "new-id")

    history = session_service.get_history("s1")
    assert history[0]["speaker_id"] == "new-id"
    assert history[2]["speaker_id"] == "new-id"
    assert "speaker_id" not in history[1] or history[1].get("speaker_id") != "old-id"
