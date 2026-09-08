import asyncio
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class SessionService:
    def __init__(self, timeout: int) -> None:
        self.timeout = timeout
        self.conversations: dict[str, list[dict]] = defaultdict(list)
        self.session_timers: dict[str, asyncio.Task] = {}

    def get_history(self, session_id: str) -> list[dict]:
        return self.conversations.get(session_id, [])

    def add_turn(self, session_id: str, turn: dict) -> None:
        self.conversations[session_id].append(turn)

    def reassign_speaker(self, session_id: str, old_speaker_id: str, new_speaker_id: str) -> None:
        """Update all in-memory turns from old_speaker_id to new_speaker_id."""
        for turn in self.conversations.get(session_id, []):
            if turn.get("speaker_id") == old_speaker_id:
                turn["speaker_id"] = new_speaker_id

    async def close_session(self, session_id: str) -> None:
        turns = self.conversations.pop(session_id, [])
        logger.info("session %s closed, %d turns in memory", session_id, len(turns))

    def schedule_idle_cleanup(self, session_id: str) -> None:
        existing = self.session_timers.pop(session_id, None)
        if existing:
            existing.cancel()

        async def delayed() -> None:
            await asyncio.sleep(self.timeout)
            await self.close_session(session_id)
            self.session_timers.pop(session_id, None)

        self.session_timers[session_id] = asyncio.create_task(delayed())
        logger.debug("session %s idle timer reset: %ds", session_id, self.timeout)
