"""Background dreaming process — distills raw turns into summaries."""

import asyncio
import logging

from config import ProfileRepository
from llm import LLMService
from memory import MemoryService

logger = logging.getLogger(__name__)

DREAM_PROMPT = """\
You are distilling conversation history into a biographical summary.

Below are conversation turns with this person and the current summary (if any).
Produce an updated summary that captures:
- Identity (name, role, background)
- Preferences and interests
- Current projects and context
- Notable topics discussed

Keep it concise (2-3 paragraphs). Prefer specifics over generalities.
If the person contradicts something in the existing summary, update it.

Current summary:
{existing_summary}

Conversation turns:
{turns}

Updated summary:
"""


class DreamingService:
    def __init__(
        self,
        llm_service: LLMService,
        memory_service: MemoryService,
        profile_repo: ProfileRepository,
        interval_secs: int,
        retention_turns: int,
    ) -> None:
        self.llm = llm_service
        self.memory = memory_service
        self.profile_repo = profile_repo
        self.interval_secs = interval_secs
        self.retention_turns = retention_turns
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop())
            logger.info("dreaming service started (interval=%ds)", self.interval_secs)

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            logger.info("dreaming service stopped")

    async def _run_loop(self) -> None:
        while True:
            await asyncio.sleep(self.interval_secs)
            try:
                await self.dream_all()
            except Exception:
                logger.exception("dreaming cycle failed")

    async def dream_all(self) -> None:
        dreamable = await self.memory.get_dreamable_speakers()
        if not dreamable:
            return

        logger.info("dreaming cycle: %d speakers with undreamed turns", len(dreamable))
        profile = self.profile_repo.get_profile()

        for speaker in dreamable:
            speaker_id = speaker.get("speaker_id")
            if not speaker_id:
                continue
            try:
                await self._dream_speaker(speaker_id, speaker, profile)
            except Exception:
                logger.exception("dreaming failed for speaker %s", speaker_id)

    async def _dream_speaker(self, speaker_id: str, speaker_info: dict, profile) -> None:
        existing_summary = speaker_info.get("summary") or "No summary yet."
        dreamed_up_to = speaker_info.get("dreamed_up_to")

        turns_text = await self.memory.get_undreamed_turns(
            speaker_id, after=dreamed_up_to, limit=500
        )
        if not turns_text:
            return

        prompt = DREAM_PROMPT.format(
            existing_summary=existing_summary,
            turns=turns_text,
        )

        messages = [
            {"role": "system", "content": "You are a memory distillation assistant."},
            {"role": "user", "content": prompt},
        ]

        result = await self.llm._complete(
            messages=messages,
            model=profile.model,
            tools=[],
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            thinking_enabled=False,
            reasoning_effort=None,
        )

        summary = result.text.strip()
        if not summary:
            logger.warning("dreaming produced empty summary for speaker %s", speaker_id)
            return

        await self.memory.upsert_summary(speaker_id, summary)
        logger.info("dreamed summary for speaker %s (%d chars)", speaker_id, len(summary))

        await self.memory.prune_old_turns(speaker_id, self.retention_turns)
