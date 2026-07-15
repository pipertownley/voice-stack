import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from settings import Settings  # noqa: E402
from store import Store  # noqa: E402


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "test.db"))
    yield s
    s.close()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        db_path=str(tmp_path / "test.db"),
        match_threshold=0.4,
        min_accumulation_ms=1000,
        pool_min_size=3,
        pool_window_days=30,
    )


def make_vector(seed: int, dim: int = 192) -> np.ndarray:
    """Deterministic unit vector; different seeds are (almost) orthogonal."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)
