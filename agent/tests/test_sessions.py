"""Tests for sessions.SessionService."""

import asyncio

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
async def test_idle_timer_drops_the_history(session_service: SessionService) -> None:
    """The idle timer is the only thing that ends a session."""
    session_service.timeout = 0
    session_service.add_turn("s1", {"role": "user", "text": "I like pizza", "speaker": "Alice"})

    session_service.schedule_idle_cleanup("s1")
    await asyncio.sleep(0.01)

    assert session_service.get_history("s1") == []
    assert "s1" not in session_service.session_timers


@pytest.mark.asyncio
async def test_schedule_idle_cleanup_replaces_timer(session_service: SessionService) -> None:
    session_service.timeout = 3600  # long enough that it won't fire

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
