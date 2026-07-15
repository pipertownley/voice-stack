import numpy as np
from conftest import make_vector

from store import Store


def test_schema_init_and_speaker_crud(store):
    speaker = store.create_speaker(role="user")
    assert speaker.name is None
    assert speaker.provisional is False
    assert store.get_speaker(speaker.id).id == speaker.id
    assert store.get_speaker("nonexistent") is None

    store.set_speaker_name(speaker.id, "Alice")
    assert store.get_speaker(speaker.id).name == "Alice"
    assert store.find_speaker_by_name("Alice", "user").id == speaker.id
    assert store.find_speaker_by_name("Alice", "agent") is None


def test_provisional_lifecycle(store):
    prov = store.create_speaker(role="user", provisional=True, session_id="s1")
    assert prov.provisional is True
    assert prov.created_by_session == "s1"
    assert store.find_session_provisional("s1").id == prov.id
    assert store.find_session_provisional("s2") is None

    # Naming makes a speaker permanent.
    store.set_speaker_name(prov.id, "Dave")
    assert store.get_speaker(prov.id).provisional is False


def test_purge_provisional_respects_ttl_and_permanence(store):
    prov = store.create_speaker(role="user", provisional=True, session_id="s1")
    named = store.create_speaker(role="user", name="Alice")
    store.insert_embedding(prov.id, make_vector(1))
    store.conn.execute(
        "UPDATE speakers SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-30 days')"
    )
    store.conn.commit()

    assert store.purge_provisional_speakers(ttl_days=7) == 1
    assert store.get_speaker(prov.id) is None
    assert store.get_speaker(named.id) is not None
    assert store.counts() == (1, 0)  # embedding cascaded away


def test_migration_adds_columns_to_old_db(tmp_path):
    import sqlite3

    db = str(tmp_path / "old.db")
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE speakers (
            id TEXT PRIMARY KEY, name TEXT,
            role TEXT NOT NULL CHECK (role IN ('user','agent')),
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
        INSERT INTO speakers (id, name, role) VALUES ('old-1', 'Piper', 'user');
        """
    )
    conn.commit()
    conn.close()

    migrated = Store(db)
    speaker = migrated.get_speaker("old-1")
    assert speaker.name == "Piper"
    assert speaker.provisional is False  # existing named speakers stay permanent
    migrated.close()


def test_embeddings_roundtrip(store):
    speaker = store.create_speaker(role="user")
    vec = make_vector(1)
    store.insert_embedding(speaker.id, vec)

    loaded = store.load_embeddings()
    assert len(loaded) == 1
    assert loaded[0][0] == speaker.id
    np.testing.assert_allclose(loaded[0][1], vec, rtol=1e-6)


def test_merge_moves_pool_and_deletes_source(store):
    source = store.create_speaker(role="user")
    target = store.create_speaker(role="user", name="Alice")
    store.insert_embedding(source.id, make_vector(1))
    store.insert_embedding(source.id, make_vector(2))
    store.insert_embedding(target.id, make_vector(3))

    store.merge_speakers(source.id, target.id)

    assert store.get_speaker(source.id) is None
    assert all(sid == target.id for sid, _ in store.load_embeddings())
    assert store.counts() == (1, 3)


def test_purge_keeps_newest_per_speaker(store):
    speaker = store.create_speaker(role="user")
    # Backdate 5 embeddings beyond the window, plus one fresh.
    for i in range(5):
        store.insert_embedding(speaker.id, make_vector(i))
    store.conn.execute(
        "UPDATE embeddings SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-60 days')"
    )
    store.conn.commit()
    store.insert_embedding(speaker.id, make_vector(99))

    deleted = store.purge_embeddings(min_per_speaker=3, window_days=30)

    assert deleted == 3  # 6 total, keep newest 3
    assert store.counts() == (1, 3)


def test_purge_respects_window(store):
    speaker = store.create_speaker(role="user")
    for i in range(5):
        store.insert_embedding(speaker.id, make_vector(i))
    # All recent: nothing purged even beyond min_per_speaker.
    assert store.purge_embeddings(min_per_speaker=3, window_days=30) == 0


def test_model_change_wipes_embeddings(tmp_path):
    store = Store(str(tmp_path / "meta.db"))
    assert store.ensure_model("titanet_large", 192) is False  # first run
    speaker = store.create_speaker(role="user")
    store.insert_embedding(speaker.id, make_vector(1))

    assert store.ensure_model("titanet_large", 192) is False  # unchanged
    assert store.counts() == (1, 1)

    assert store.ensure_model("other_model", 256) is True  # model swap
    assert store.counts() == (1, 0)  # embeddings wiped, speakers kept
    store.close()


def test_import_is_idempotent_upsert(store):
    spec = {
        "id": "11111111-1111-1111-1111-111111111111",
        "name": "Alice",
        "role": "user",
        "embeddings": [make_vector(1).tolist()],
    }
    assert store.import_speakers([spec]) == 1
    assert store.import_speakers([spec]) == 1  # re-run: no duplicates

    assert store.counts() == (1, 1)
    assert store.find_speaker_by_name("Alice", "user").id == spec["id"]


def test_import_with_empty_pool(store):
    spec = {"id": "22222222-2222-2222-2222-222222222222", "name": "Bob", "role": "user"}
    store.import_speakers([spec])
    assert store.counts() == (1, 0)
