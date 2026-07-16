"""Environment-driven configuration for the voice-identity service."""

import os
from dataclasses import dataclass, field


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


@dataclass
class Settings:
    model_name: str = field(default_factory=lambda: os.environ.get("MODEL_NAME", "titanet_large"))
    db_path: str = field(default_factory=lambda: os.environ.get("DB_PATH", "voice_identity.db"))
    # Cosine distance below which an embedding is considered the same speaker.
    match_threshold: float = field(default_factory=lambda: _env_float("MATCH_THRESHOLD", 0.4))
    # A match only counts if the runner-up permanent speaker is at least this
    # much farther away; otherwise the voice is ambiguous and stays temporary.
    ambiguity_margin: float = field(default_factory=lambda: _env_float("AMBIGUITY_MARGIN", 0.1))
    # Continuity may fold an unmatched utterance into the *permanent* speaker
    # who was just talking, but only within this distance. Deliberately strict:
    # folding into a permanent pool is irreversible.
    confirmed_fold_max_distance: float = field(
        default_factory=lambda: _env_float("CONFIRMED_FOLD_MAX_DISTANCE", 0.5)
    )
    # Folding into a *temporary* pool is lower stakes, but that pool may be
    # named later — so a clearly different voice still gets its own identity.
    provisional_fold_max_distance: float = field(
        default_factory=lambda: _env_float("PROVISIONAL_FOLD_MAX_DISTANCE", 0.65)
    )
    # Temporary speakers nobody ever named expire after this many days.
    provisional_ttl_days: int = field(default_factory=lambda: _env_int("PROVISIONAL_TTL_DAYS", 7))
    # The trust floor. Below this, an embedding is treated as evidence of
    # nothing: it is never added to a pool and never founds a new identity.
    # 2000ms is measured, not guessed — in a real session every utterance
    # >= 2.1s landed 0.10-0.39 from its speaker, while the two that fell
    # under 1.5s landed 0.52 and 0.77 and got mistaken for strangers.
    min_accumulation_ms: int = field(default_factory=lambda: _env_int("MIN_ACCUMULATION_MS", 2000))
    # Retention: always keep the newest N embeddings per speaker...
    pool_min_size: int = field(default_factory=lambda: _env_int("POOL_MIN_SIZE", 3))
    # ...and delete anything older than this window.
    pool_window_days: int = field(default_factory=lambda: _env_int("POOL_WINDOW_DAYS", 30))
    purge_interval_seconds: int = field(default_factory=lambda: _env_int("PURGE_INTERVAL_SECONDS", 3600))
