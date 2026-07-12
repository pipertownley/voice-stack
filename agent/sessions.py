import asyncio
import logging
from collections import defaultdict

from config import ProfileRepository
from llm import LLMService
from memory import MemoryService

logger = logging.getLogger(__name__)


class SessionService:
    def __init__(
        self,
        llm_service: LLMService,
        memory_service: MemoryService,
        profile_repo: ProfileRepository,
        timeout: int,
    ) -> None:
        self.llm = llm_service
        self.memory = memory_service
        self.profile_repo = profile_repo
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

    async def summarize_and_close(self, session_id: str) -> None:
        turns = self.conversations.pop(session_id, [])
        if not turns or len(turns) < 2:
            return

        default_profile = self.profile_repo.get_profile()
        await self.memory.save_conversation_turns(turns, agent_id=default_profile.id)

        speakers_in_session: dict[str, str] = {}
        for turn in turns:
            sid = turn.get("speaker_id")
            label = turn.get("speaker", "Unknown User")
            if sid and sid not in speakers_in_session:
                speakers_in_session[sid] = label

        for sid, label in speakers_in_session.items():
            speaker_turns = [t for t in turns if t.get("speaker_id") == sid]
            msgs: list[dict] = [
                {
                    "role": "system",
                    "content": (
                        f"Extract important facts about {label}. "
                        "Only call remember_fact for things you'd need in future conversations "
                        "(names, preferences, important context). Skip trivia."
                    ),
                },
            ]
            for turn in speaker_turns:
                if turn.get("role") == "user":
                    msgs.append({"role": "user", "content": turn["text"]})
                else:
                    msgs.append({"role": "assistant", "content": turn["text"]})

            try:
                await self.llm.run_llm(msgs, speaker_id=sid, profile=default_profile)
                logger.info("session %s summarized for speaker %s", session_id, label)
            except Exception as e:
                logger.error(
                    "session %s summarization failed for speaker %s: %s",
                    session_id,
                    label,
                    e,
                )

    def schedule_idle_cleanup(self, session_id: str) -> None:
        existing = self.session_timers.pop(session_id, None)
        if existing:
            existing.cancel()

        async def delayed() -> None:
            await asyncio.sleep(self.timeout)
            await self.summarize_and_close(session_id)
            self.session_timers.pop(session_id, None)

        self.session_timers[session_id] = asyncio.create_task(delayed())
        logger.debug("session %s idle timer reset: %ds", session_id, self.timeout)
