"""SQLite persistence for speakers and their voice-embedding pools.

All access is synchronous sqlite3; callers serialize writes behind
IdentityService's asyncio lock, and individual statements are microseconds
at this data volume (a handful of speakers, retention-purged pools).
"""

import sqlite3
import uuid
from dataclasses import dataclass

import numpy as np

VALID_ROLES = ("user", "agent")

SCHEMA = """
CREATE TABLE IF NOT EXISTS speakers (
    id                 TEXT PRIMARY KEY,
    name               TEXT,
    role               TEXT NOT NULL CHECK (role IN ('user', 'agent')),
    provisional        INTEGER NOT NULL DEFAULT 0,
    created_by_session TEXT,
    created_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_speakers_named_role
    ON speakers(name, role) WHERE name IS NOT NULL;

CREATE TABLE IF NOT EXISTS embeddings (
    id         TEXT PRIMARY KEY,
    speaker_id TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    vector     BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_embeddings_speaker ON embeddings(speaker_id);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass
class Speaker:
    id: str
    name: str | None
    role: str
    provisional: bool
    created_by_session: str | None
    created_at: str


SPEAKER_COLUMNS = "id, name, role, provisional, created_by_session, created_at"


def _speaker_from_row(row) -> Speaker:
    return Speaker(row[0], row[1], row[2], bool(row[3]), row[4], row[5])


class Store:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self._migrate_columns()
        self.conn.commit()

    def _migrate_columns(self) -> None:
        """Bring a pre-provisional database up to the current schema.
        Existing speakers were all named/enrolled, so they stay permanent."""
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(speakers)")}
        if "provisional" not in existing:
            self.conn.execute(
                "ALTER TABLE speakers ADD COLUMN provisional INTEGER NOT NULL DEFAULT 0"
            )
        if "created_by_session" not in existing:
            self.conn.execute("ALTER TABLE speakers ADD COLUMN created_by_session TEXT")

    def close(self) -> None:
        self.conn.close()

    def ensure_model(self, model_name: str, embedding_dim: int) -> bool:
        """Record the model/dim in meta; wipe all embeddings if either changed.

        Returns True if a wipe happened.
        """
        cur = self.conn.execute("SELECT key, value FROM meta WHERE key IN ('model_name', 'embedding_dim')")
        meta = dict(cur.fetchall())
        current = (meta.get("model_name"), meta.get("embedding_dim"))
        wanted = (model_name, str(embedding_dim))

        wiped = False
        if meta and current != wanted:
            self.conn.execute("DELETE FROM embeddings")
            wiped = True
        self.conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [("model_name", model_name), ("embedding_dim", str(embedding_dim))],
        )
        self.conn.commit()
        return wiped

    # -- speakers ----------------------------------------------------------

    def create_speaker(
        self,
        role: str,
        name: str | None = None,
        speaker_id: str | None = None,
        provisional: bool = False,
        session_id: str | None = None,
    ) -> Speaker:
        speaker_id = speaker_id or str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO speakers (id, name, role, provisional, created_by_session) VALUES (?, ?, ?, ?, ?)",
            (speaker_id, name, role, int(provisional), session_id),
        )
        self.conn.commit()
        return self.get_speaker(speaker_id)

    def get_speaker(self, speaker_id: str) -> Speaker | None:
        row = self.conn.execute(
            f"SELECT {SPEAKER_COLUMNS} FROM speakers WHERE id = ?", (speaker_id,)
        ).fetchone()
        return _speaker_from_row(row) if row else None

    def find_speaker_by_name(self, name: str, role: str) -> Speaker | None:
        row = self.conn.execute(
            f"SELECT {SPEAKER_COLUMNS} FROM speakers WHERE name = ? AND role = ?",
            (name, role),
        ).fetchone()
        return _speaker_from_row(row) if row else None

    def find_session_provisional(self, session_id: str) -> Speaker | None:
        row = self.conn.execute(
            f"SELECT {SPEAKER_COLUMNS} FROM speakers WHERE provisional = 1 AND created_by_session = ? ORDER BY created_at DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return _speaker_from_row(row) if row else None

    def set_speaker_name(self, speaker_id: str, name: str) -> None:
        """Naming a speaker is what makes them permanent."""
        self.conn.execute(
            "UPDATE speakers SET name = ?, provisional = 0 WHERE id = ?", (name, speaker_id)
        )
        self.conn.commit()

    def confirm_speaker(self, speaker_id: str) -> None:
        self.conn.execute("UPDATE speakers SET provisional = 0 WHERE id = ?", (speaker_id,))
        self.conn.commit()

    def purge_provisional_speakers(self, ttl_days: int) -> int:
        """Expire temporary speakers nobody ever named. Embeddings cascade."""
        cur = self.conn.execute(
            "DELETE FROM speakers WHERE provisional = 1 AND created_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)",
            (f"-{ttl_days} days",),
        )
        self.conn.commit()
        return cur.rowcount

    def list_speakers(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT s.id, s.name, s.role, s.provisional, s.created_at, COUNT(e.id)
            FROM speakers s LEFT JOIN embeddings e ON e.speaker_id = s.id
            GROUP BY s.id ORDER BY s.created_at
            """
        ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "role": r[2],
                "provisional": bool(r[3]),
                "created_at": r[4],
                "pool_size": r[5],
            }
            for r in rows
        ]

    def merge_speakers(self, source_id: str, target_id: str) -> None:
        """Move source's embedding pool to target and delete the source row."""
        self.conn.execute("UPDATE embeddings SET speaker_id = ? WHERE speaker_id = ?", (target_id, source_id))
        self.conn.execute("DELETE FROM speakers WHERE id = ?", (source_id,))
        self.conn.commit()

    # -- embeddings --------------------------------------------------------

    def insert_embedding(self, speaker_id: str, vector: np.ndarray) -> None:
        self.conn.execute(
            "INSERT INTO embeddings (id, speaker_id, vector) VALUES (?, ?, ?)",
            (str(uuid.uuid4()), speaker_id, vector.astype(np.float32).tobytes()),
        )
        self.conn.commit()

    def load_embeddings(self) -> list[tuple[str, np.ndarray]]:
        """All (speaker_id, vector) pairs, for building the in-memory index."""
        rows = self.conn.execute("SELECT speaker_id, vector FROM embeddings").fetchall()
        return [(sid, np.frombuffer(blob, dtype=np.float32)) for sid, blob in rows]

    def load_speaker_meta(self) -> dict[str, Speaker]:
        rows = self.conn.execute(f"SELECT {SPEAKER_COLUMNS} FROM speakers").fetchall()
        return {row[0]: _speaker_from_row(row) for row in rows}

    def counts(self) -> tuple[int, int]:
        speakers = self.conn.execute("SELECT COUNT(*) FROM speakers").fetchone()[0]
        embeddings = self.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        return speakers, embeddings

    def purge_embeddings(self, min_per_speaker: int, window_days: int) -> int:
        """Delete embeddings older than the window, always keeping each
        speaker's newest `min_per_speaker`. Returns rows deleted."""
        cur = self.conn.execute(
            """
            DELETE FROM embeddings WHERE id IN (
                SELECT id FROM (
                    SELECT id,
                           created_at,
                           ROW_NUMBER() OVER (
                               PARTITION BY speaker_id ORDER BY created_at DESC
                           ) AS rank
                    FROM embeddings
                )
                WHERE rank > ?
                  AND created_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)
            )
            """,
            (min_per_speaker, f"-{window_days} days"),
        )
        self.conn.commit()
        return cur.rowcount

    # -- bulk import (seed script) ------------------------------------------

    def import_speakers(self, speakers: list[dict]) -> int:
        """Idempotent upsert-by-id of speakers with optional embedding pools."""
        imported = 0
        for spec in speakers:
            self.conn.execute(
                """
                INSERT INTO speakers (id, name, role) VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET name = excluded.name, role = excluded.role
                """,
                (spec["id"], spec.get("name"), spec["role"]),
            )
            vectors = spec.get("embeddings", [])
            if vectors:
                # Replace the pool wholesale so re-running an import is idempotent.
                self.conn.execute("DELETE FROM embeddings WHERE speaker_id = ?", (spec["id"],))
                for vector in vectors:
                    self.conn.execute(
                        "INSERT INTO embeddings (id, speaker_id, vector) VALUES (?, ?, ?)",
                        (str(uuid.uuid4()), spec["id"], np.asarray(vector, dtype=np.float32).tobytes()),
                    )
            imported += 1
        self.conn.commit()
        return imported
