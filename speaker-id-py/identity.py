"""Voice-identity logic: match utterances to speakers without ever
committing to an identity the evidence can't defend.

Principles (see the plan / conversation that produced this):
- Permanent (confirmed) speakers are ones somebody named or enrolled.
  Everything else is provisional: session-scoped, disposable, expiring.
- A wrong split costs a re-introduction; a wrong merge is forever.
  Every gate below leans toward splitting.
- "Close to two permanent people" is never resolved by guessing. The
  voice stays provisional and the decision waits for more evidence.

The in-memory index mirrors the embeddings table; matching is a
brute-force cosine scan (sub-millisecond at this scale, far cheaper than
the TitaNet inference that precedes it). Everything that reads or
mutates state runs under one asyncio lock; inference happens outside it.
Requires a single worker process.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from log_config import get_logger
from settings import Settings
from store import Speaker, Store

logger = get_logger(__name__)

SAMPLE_RATE = 16_000
BYTES_PER_SAMPLE = 2
EMBEDDING_DIM = 192  # titanet_large output size; meta-checked against the store at startup

# A provisional pool needs at least this many samples before its pooled
# voiceprint is trusted to silently resolve into a permanent speaker.
RESOLUTION_MIN_POOL = 3

# Signature: raw 16-bit/16kHz PCM in, embedding vector out.
Embedder = Callable[[bytes], Awaitable[np.ndarray]]


@dataclass
class Candidate:
    speaker_id: str
    label: str | None
    distance: float


@dataclass
class IdentifyResult:
    speaker_id: str
    role: str
    label: str | None
    verdict: str  # "matched" | "folded" | "ambiguous" | "new" | "untrusted"
    provisional: bool
    distance: float | None
    accumulated: bool
    duration_ms: int
    resolved_from: str | None = None
    candidates: list[Candidate] = field(default_factory=list)


@dataclass
class EnrollResult:
    speaker_id: str
    merged: bool


@dataclass
class LabelResult:
    speaker_id: str  # canonical id after any merge
    merged: bool
    merged_from: str | None


class UnknownSpeakerError(Exception):
    pass


class NamedSourceMergeError(Exception):
    """Refusing to merge a named speaker as the source of a plain merge;
    named speakers are only folded via the label-collision path, which
    resolves which name is canonical."""


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


class IdentityService:
    def __init__(self, store: Store, settings: Settings, embedder: Embedder):
        self.store = store
        self.settings = settings
        self.embedder = embedder
        self._lock = asyncio.Lock()
        self._index: list[tuple[str, np.ndarray]] = []  # (speaker_id, normalized vector)
        self._reload_index()

    def _reload_index(self) -> None:
        self._index = [(sid, _normalize(vec)) for sid, vec in self.store.load_embeddings()]

    # -- scoring -------------------------------------------------------------

    def _distances_by_speaker(
        self, vector: np.ndarray, speaker_ids: set[str] | None = None
    ) -> dict[str, float]:
        """Nearest-neighbor cosine distance to each speaker's pool."""
        distances: dict[str, float] = {}
        for sid, vec in self._index:
            if speaker_ids is not None and sid not in speaker_ids:
                continue
            d = float(1.0 - vec @ vector)
            if d < distances.get(sid, np.inf):
                distances[sid] = d
        return distances

    @staticmethod
    def _ranked(distances: dict[str, float]) -> list[tuple[str, float]]:
        return sorted(distances.items(), key=lambda kv: kv[1])

    def _pool_vectors(self, speaker_id: str) -> list[np.ndarray]:
        return [vec for sid, vec in self._index if sid == speaker_id]

    def _add_to_pool(self, speaker_id: str, vector: np.ndarray) -> None:
        self.store.insert_embedding(speaker_id, vector)
        self._index.append((speaker_id, vector))

    def _merge_locked(self, source_id: str, target_id: str) -> None:
        """Move source's pool into target and delete source. Caller holds the lock."""
        self.store.merge_speakers(source_id, target_id)
        self._index = [
            (target_id if sid == source_id else sid, vec) for sid, vec in self._index
        ]

    # -- identify ------------------------------------------------------------

    async def identify(
        self, pcm: bytes, session_id: str | None = None, hint_id: str | None = None
    ) -> IdentifyResult:
        duration_ms = len(pcm) // BYTES_PER_SAMPLE * 1000 // SAMPLE_RATE
        vector = _normalize(await self.embedder(pcm))
        long_enough = duration_ms >= self.settings.min_accumulation_ms

        async with self._lock:
            speakers = self.store.load_speaker_meta()
            hint = speakers.get(hint_id) if hint_id else None
            session_prov = (
                self.store.find_session_provisional(session_id) if session_id else None
            )

            # Score against permanent pools plus this session's provisional.
            # Other sessions' provisionals are invisible: they're private
            # scratch space, not identities anyone can match.
            eligible = {sid for sid, s in speakers.items() if not s.provisional}
            if session_prov:
                eligible.add(session_prov.id)
            distances = self._distances_by_speaker(vector, eligible)
            ranked = self._ranked(distances)
            confirmed_ranked = [
                (sid, d) for sid, d in ranked if not speakers[sid].provisional
            ]

            self._log_candidates(ranked, speakers, session_id)

            # 1) A clear match to a permanent speaker.
            if confirmed_ranked and confirmed_ranked[0][1] < self.settings.match_threshold:
                best_id, best_d = confirmed_ranked[0]
                runner_up = confirmed_ranked[1] if len(confirmed_ranked) > 1 else None
                if (
                    runner_up is None
                    or runner_up[1] - best_d >= self.settings.ambiguity_margin
                ):
                    return self._conclude_match(
                        speakers[best_id], best_d, vector, long_enough,
                        duration_ms, session_prov,
                    )
                # Two permanent voices both explain this utterance: never
                # guess. Park it on the session provisional and wait.
                return self._conclude_ambiguous(
                    vector, long_enough, duration_ms, session_id, session_prov,
                    candidates=[
                        Candidate(sid, speakers[sid].name, d)
                        for sid, d in confirmed_ranked[:3]
                    ],
                )

            # 2) The session's own provisional participant keeps talking.
            if session_prov and distances.get(session_prov.id, np.inf) < self.settings.match_threshold:
                return await self._continue_provisional(
                    session_prov, distances[session_prov.id], vector, long_enough,
                    duration_ms, speakers,
                )

            # 3) No match — can continuity fold this into who was just talking?
            if hint is not None and hint.role == "user":
                d_hint = distances.get(hint.id, np.inf)
                if hint.provisional:
                    # Folding into scratch space is cheap but not free: this
                    # pool may be named later, so a clearly different voice
                    # (a second stranger) must not join it.
                    if d_hint < self.settings.provisional_fold_max_distance:
                        return await self._continue_provisional(
                            hint, d_hint, vector, long_enough, duration_ms,
                            speakers, verdict="folded",
                        )
                else:
                    # Folding into a permanent pool is irreversible: require
                    # the voice to be close AND unambiguously theirs.
                    others = [d for sid, d in confirmed_ranked if sid != hint.id]
                    unambiguous = (
                        not others or others[0] - d_hint >= self.settings.ambiguity_margin
                    )
                    if d_hint < self.settings.confirmed_fold_max_distance and unambiguous:
                        if long_enough:
                            self._add_to_pool(hint.id, vector)
                        logger.info(
                            "folded into permanent speaker",
                            speaker_id=hint.id, label=hint.name,
                            distance=round(d_hint, 4), accumulated=long_enough,
                        )
                        return IdentifyResult(
                            speaker_id=hint.id, role=hint.role, label=hint.name,
                            verdict="folded", provisional=False,
                            distance=d_hint, accumulated=long_enough,
                            duration_ms=duration_ms,
                        )

            # 3b) Too short to mean anything. `long_enough` already says this
            # embedding is too weak to grow a pool; founding a whole identity
            # on it is a larger claim on the same weak evidence. A short
            # utterance that matches nothing is far more often a bad
            # voiceprint than a new person walking in mid-conversation, so
            # stay with whoever was talking and store nothing. A wrong guess
            # here dies with the turn; a new identity would outlive the
            # session and split the speaker's memories in two.
            if not long_enough and hint is not None and hint.role == "user":
                return self._conclude_untrusted(hint, distances.get(hint.id), duration_ms)

            # 4) Nothing explains this voice: a new provisional participant.
            return self._conclude_new(vector, duration_ms, session_id, session_prov, distances)

    def _conclude_match(
        self, speaker: Speaker, distance: float, vector: np.ndarray,
        long_enough: bool, duration_ms: int, session_prov: Speaker | None,
    ) -> IdentifyResult:
        accumulated = speaker.role == "user" and long_enough
        if accumulated:
            self._add_to_pool(speaker.id, vector)
        logger.info(
            "speaker matched", speaker_id=speaker.id, label=speaker.name,
            role=speaker.role, distance=round(distance, 4), accumulated=accumulated,
        )
        return IdentifyResult(
            speaker_id=speaker.id, role=speaker.role, label=speaker.name,
            verdict="matched", provisional=False, distance=distance,
            accumulated=accumulated, duration_ms=duration_ms,
        )

    async def _continue_provisional(
        self, prov: Speaker, distance: float, vector: np.ndarray,
        long_enough: bool, duration_ms: int, speakers: dict[str, Speaker],
        verdict: str = "matched",
    ) -> IdentifyResult:
        if long_enough:
            self._add_to_pool(prov.id, vector)

        # Silent late resolution: with enough pooled evidence, a provisional
        # voice may become confidently, unambiguously one known person.
        resolved = self._try_resolve(prov, speakers)
        if resolved is not None:
            target, centroid_d = resolved
            self._merge_locked(prov.id, target.id)
            logger.info(
                "provisional resolved into permanent speaker",
                provisional=prov.id, speaker_id=target.id, label=target.name,
                centroid_distance=round(centroid_d, 4),
            )
            return IdentifyResult(
                speaker_id=target.id, role=target.role, label=target.name,
                verdict="matched", provisional=False, distance=distance,
                accumulated=long_enough, duration_ms=duration_ms,
                resolved_from=prov.id,
            )

        logger.info(
            "provisional continues", speaker_id=prov.id,
            distance=round(distance, 4), accumulated=long_enough,
        )
        return IdentifyResult(
            speaker_id=prov.id, role="user", label=None, verdict=verdict,
            provisional=True, distance=distance, accumulated=long_enough,
            duration_ms=duration_ms,
        )

    def _conclude_untrusted(
        self, hint: Speaker, distance: float | None, duration_ms: int
    ) -> IdentifyResult:
        """Attribute a too-short utterance to whoever was already talking.

        Nothing is written: no pool grows, no identity is created. The
        embedding that got us here is not evidence, so it leaves no trace.
        """
        d = None if distance is None or not np.isfinite(distance) else float(distance)
        logger.info(
            "utterance too short to trust; keeping current speaker",
            speaker_id=hint.id, label=hint.name, duration_ms=duration_ms,
            distance=round(d, 4) if d is not None else None,
        )
        return IdentifyResult(
            speaker_id=hint.id, role=hint.role, label=hint.name,
            verdict="untrusted", provisional=hint.provisional, distance=d,
            accumulated=False, duration_ms=duration_ms,
        )

    def _conclude_ambiguous(
        self, vector: np.ndarray, long_enough: bool, duration_ms: int,
        session_id: str | None, session_prov: Speaker | None,
        candidates: list[Candidate],
    ) -> IdentifyResult:
        prov = session_prov or self.store.create_speaker(
            role="user", provisional=True, session_id=session_id
        )
        if session_prov is None or long_enough:
            self._add_to_pool(prov.id, vector)
        logger.info(
            "ambiguous between permanent speakers; keeping provisional",
            provisional=prov.id,
            candidates=[(c.speaker_id, c.label, round(c.distance, 4)) for c in candidates],
        )
        return IdentifyResult(
            speaker_id=prov.id, role="user", label=None, verdict="ambiguous",
            provisional=True, distance=None, accumulated=True,
            duration_ms=duration_ms, candidates=candidates,
        )

    def _conclude_new(
        self, vector: np.ndarray, duration_ms: int, session_id: str | None,
        session_prov: Speaker | None, distances: dict[str, float],
    ) -> IdentifyResult:
        prov = self.store.create_speaker(
            role="user", provisional=True, session_id=session_id
        )
        # First embedding always stored: an empty pool could never match again.
        self._add_to_pool(prov.id, vector)
        logger.info("new provisional speaker", speaker_id=prov.id, session_id=session_id)
        return IdentifyResult(
            speaker_id=prov.id, role="user", label=None, verdict="new",
            provisional=True, distance=None, accumulated=True,
            duration_ms=duration_ms,
        )

    def _try_resolve(
        self, prov: Speaker, speakers: dict[str, Speaker]
    ) -> tuple[Speaker, float] | None:
        """Should this provisional pool silently become a known person?
        Only with enough samples, a close pooled voiceprint, and no
        plausible second candidate."""
        pool = self._pool_vectors(prov.id)
        if len(pool) < RESOLUTION_MIN_POOL:
            return None
        centroid = _normalize(np.mean(pool, axis=0))
        confirmed_users = {
            sid for sid, s in speakers.items()
            if not s.provisional and s.role == "user"
        }
        distances = self._distances_by_speaker(centroid, confirmed_users)
        ranked = self._ranked(distances)
        if not ranked or ranked[0][1] >= self.settings.match_threshold:
            return None
        if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < self.settings.ambiguity_margin:
            return None
        return speakers[ranked[0][0]], ranked[0][1]

    def _log_candidates(
        self, ranked: list[tuple[str, float]], speakers: dict[str, Speaker],
        session_id: str | None,
    ) -> None:
        top = [
            {
                "speaker_id": sid,
                "label": speakers[sid].name,
                "provisional": speakers[sid].provisional,
                "distance": round(d, 4),
            }
            for sid, d in ranked[:3]
        ]
        logger.info("identify candidates", session_id=session_id, top=top)

    # -- enrollment / labeling / merging --------------------------------------

    async def enroll(self, role: str, name: str, pcm: bytes) -> EnrollResult:
        vector = _normalize(await self.embedder(pcm))

        async with self._lock:
            existing = self.store.find_speaker_by_name(name, role)
            if existing is not None:
                # Re-enrollment grows the existing pool and keeps the id.
                self._add_to_pool(existing.id, vector)
                logger.info("re-enrolled speaker", speaker_id=existing.id, name=name, role=role)
                return EnrollResult(speaker_id=existing.id, merged=False)

            speaker = self.store.create_speaker(role=role, name=name)
            self._add_to_pool(speaker.id, vector)
            logger.info("enrolled speaker", speaker_id=speaker.id, name=name, role=role)
            return EnrollResult(speaker_id=speaker.id, merged=False)

    async def set_label(self, speaker_id: str, label: str) -> LabelResult:
        async with self._lock:
            speaker = self.store.get_speaker(speaker_id)
            if speaker is None:
                raise UnknownSpeakerError(speaker_id)

            existing = self.store.find_speaker_by_name(label, speaker.role)
            if existing is not None and existing.id != speaker_id:
                # Name collision: this voice belongs to an already-known
                # speaker. Fold the pool into the canonical speaker.
                self._merge_locked(speaker_id, existing.id)
                logger.info(
                    "merged speaker on label collision",
                    source=speaker_id, canonical=existing.id, label=label,
                )
                return LabelResult(speaker_id=existing.id, merged=True, merged_from=speaker_id)

            # Naming is what makes a speaker permanent.
            self.store.set_speaker_name(speaker_id, label)
            logger.info("labeled speaker", speaker_id=speaker_id, label=label)
            return LabelResult(speaker_id=speaker_id, merged=False, merged_from=None)

    async def merge(self, source_id: str, target_id: str) -> bool:
        """Administrative fold of one speaker into another.

        Returns False (no-op) when source is already gone or equals target.
        Raises for an unknown target, and refuses a *named* source: names
        only move via the label path, which decides the canonical identity.
        """
        async with self._lock:
            if source_id == target_id:
                return False
            target = self.store.get_speaker(target_id)
            if target is None:
                raise UnknownSpeakerError(target_id)
            source = self.store.get_speaker(source_id)
            if source is None:
                return False  # already merged away
            if source.name is not None:
                raise NamedSourceMergeError(source_id)

            self._merge_locked(source_id, target_id)
            logger.info("merged speaker", source=source_id, target=target_id)
            return True

    def compare(self, a_id: str, b_id: str) -> dict:
        """How separable are two voices, in numbers? The tuning tool for
        acoustically close pairs (e.g. a parent and child)."""
        pool_a = self._pool_vectors(a_id)
        pool_b = self._pool_vectors(b_id)
        if not pool_a or not pool_b:
            raise UnknownSpeakerError(a_id if not pool_a else b_id)
        cross = [float(1.0 - va @ vb) for va in pool_a for vb in pool_b]
        centroid_d = float(
            1.0 - _normalize(np.mean(pool_a, axis=0)) @ _normalize(np.mean(pool_b, axis=0))
        )
        return {
            "pool_sizes": [len(pool_a), len(pool_b)],
            "min_distance": min(cross),
            "mean_distance": sum(cross) / len(cross),
            "max_distance": max(cross),
            "centroid_distance": centroid_d,
        }

    # -- housekeeping ----------------------------------------------------------

    async def import_speakers(self, speakers: list[dict]) -> int:
        async with self._lock:
            imported = self.store.import_speakers(speakers)
            self._reload_index()
            return imported

    async def purge_once(self) -> int:
        async with self._lock:
            deleted = self.store.purge_embeddings(
                self.settings.pool_min_size, self.settings.pool_window_days
            )
            expired = self.store.purge_provisional_speakers(self.settings.provisional_ttl_days)
            if deleted or expired:
                self._reload_index()
                logger.info("purged", embeddings=deleted, provisional_speakers=expired)
            return deleted + expired

    async def purge_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.purge_interval_seconds)
            try:
                await self.purge_once()
            except Exception:
                logger.exception("purge failed")

    def counts(self) -> tuple[int, int]:
        return self.store.counts()
