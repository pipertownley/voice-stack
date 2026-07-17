"""Background extraction sweep.

Memory forms here, off the request path. On an interval, look at every
speaker's un-extracted turn backlog and extract for those whose conversation
has either gone quiet (the topic is done — a natural boundary) or piled past a
cap (a long conversation should be processed mid-stream, not hoarded to its
end). One extraction call per speaker per fire, over their whole backlog.

Cadence is config: idle window, backlog cap, sweep interval.
"""

import asyncio
import time

import config
from log_config import get_logger

logger = get_logger(__name__)


class ExtractionSweeper:
    def __init__(self, store) -> None:
        self._store = store
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if not config.EXTRACTION_ENABLED:
            logger.info("extraction sweep disabled")
            return
        self._task = asyncio.create_task(self._loop())
        logger.info(
            "extraction sweep started",
            interval_s=config.EXTRACTION_SWEEP_INTERVAL_SECONDS,
            idle_s=config.EXTRACTION_IDLE_SECONDS,
            max_backlog=config.EXTRACTION_MAX_BACKLOG,
        )

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(config.EXTRACTION_SWEEP_INTERVAL_SECONDS)
                await self.sweep_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("extraction sweep iteration failed")

    async def sweep_once(self) -> int:
        """Run one pass. Returns the number of speakers extracted."""
        backlog = await self._store.graph.backlog()
        now = time.time()
        extracted = 0
        for row in backlog:
            speaker_id = row["speaker_id"]
            count = row["count"]
            newest = row["newest_ts"] or 0
            idle = (now - newest) >= config.EXTRACTION_IDLE_SECONDS
            overflowing = count >= config.EXTRACTION_MAX_BACKLOG
            if not (idle or overflowing):
                continue
            try:
                await self._store.extract_for(speaker_id)
                extracted += 1
            except Exception:
                logger.exception("extraction failed for speaker", speaker_id=speaker_id)
        return extracted
