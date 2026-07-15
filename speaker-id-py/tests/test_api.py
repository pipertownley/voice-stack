import numpy as np
import pytest
from conftest import make_vector
from fastapi.testclient import TestClient

import main
from identity import IdentityService
from store import Store

SAMPLE_RATE = 16_000
PCM_HEADERS = {"Content-Type": "audio/L16;rate=16000"}


def pcm_of_ms(ms: int) -> bytes:
    return b"\x00\x00" * (SAMPLE_RATE * ms // 1000)


@pytest.fixture
def client(settings, monkeypatch):
    """TestClient against the real routes, with the TitaNet embedder replaced
    by a deterministic fake keyed on the PCM body length. Requests are made
    without entering the client's context manager, so the lifespan (and the
    NeMo model load) never runs."""
    vectors: dict[int, np.ndarray] = {}

    async def fake_embedder(pcm: bytes) -> np.ndarray:
        return vectors.setdefault(len(pcm), make_vector(len(pcm)))

    identity = IdentityService(Store(settings.db_path), settings, fake_embedder)
    monkeypatch.setattr(main, "identity", identity)
    return TestClient(main.app)


def identify(client, ms: int, session="s1", hint=None):
    headers = {**PCM_HEADERS, "X-Session-ID": session}
    if hint:
        headers["X-Current-Speaker"] = hint
    return client.post("/identify", content=pcm_of_ms(ms), headers=headers)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_identify_new_then_match_within_session(client):
    first = identify(client, 1500)
    assert first.status_code == 200
    body = first.json()
    assert body["verdict"] == "new"
    assert body["provisional"] is True
    assert body["duration_ms"] == 1500
    assert body["resolved_from"] is None

    second = identify(client, 1500)
    assert second.json()["verdict"] == "matched"
    assert second.json()["speaker_id"] == body["speaker_id"]


def test_identify_hint_header_reaches_fold_logic(client):
    first = identify(client, 1500).json()
    # A different voice with the provisional hint: far apart synthetic
    # vectors refuse the fold, so this stranger gets their own identity.
    second = identify(client, 1700, hint=first["speaker_id"]).json()
    assert second["speaker_id"] != first["speaker_id"]
    assert second["verdict"] == "new"


def test_identify_rejects_bad_content_type(client):
    resp = client.post(
        "/identify", content=pcm_of_ms(100), headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 400


def test_identify_rejects_wrong_rate(client):
    resp = client.post(
        "/identify", content=pcm_of_ms(100), headers={"Content-Type": "audio/L16;rate=8000"}
    )
    assert resp.status_code == 400


def test_identify_rejects_odd_length_pcm(client):
    resp = client.post("/identify", content=b"\x00\x00\x00", headers=PCM_HEADERS)
    assert resp.status_code == 400


def test_identify_rejects_empty_body(client):
    resp = client.post("/identify", content=b"", headers=PCM_HEADERS)
    assert resp.status_code == 400


def test_enroll_and_reenroll(client):
    resp = client.post(
        "/enroll?role=agent&name=Fable", content=pcm_of_ms(3000), headers=PCM_HEADERS
    )
    assert resp.status_code == 200
    speaker_id = resp.json()["speaker_id"]

    again = client.post(
        "/enroll?role=agent&name=Fable", content=pcm_of_ms(3000), headers=PCM_HEADERS
    )
    assert again.json()["speaker_id"] == speaker_id

    speakers = client.get("/speakers").json()
    assert len(speakers) == 1
    assert speakers[0]["name"] == "Fable"
    assert speakers[0]["provisional"] is False
    assert speakers[0]["pool_size"] == 2


def test_enroll_rejects_bad_role(client):
    resp = client.post(
        "/enroll?role=alien&name=Zork", content=pcm_of_ms(3000), headers=PCM_HEADERS
    )
    assert resp.status_code == 400


def test_set_label_confirms_and_merges(client):
    first = identify(client, 1500).json()
    assert first["provisional"] is True

    labeled = client.put(
        f"/speakers/{first['speaker_id']}/label", json={"label": "Alice"}
    ).json()
    assert labeled == {
        "speaker_id": first["speaker_id"],
        "merged": False,
        "merged_from": None,
    }
    listed = client.get(f"/speakers/{first['speaker_id']}").json()
    assert listed["provisional"] is False

    # A different voice, also labeled Alice, merges into the first speaker.
    second = identify(client, 1700, session="s2").json()
    merged = client.put(
        f"/speakers/{second['speaker_id']}/label", json={"label": "Alice"}
    ).json()
    assert merged["merged"] is True
    assert merged["speaker_id"] == first["speaker_id"]
    assert len(client.get("/speakers").json()) == 1


def test_set_label_unknown_speaker_404(client):
    resp = client.put("/speakers/no-such-id/label", json={"label": "Alice"})
    assert resp.status_code == 404


def test_merge_endpoint(client):
    first = identify(client, 1500).json()
    second = identify(client, 1700, session="s2").json()

    resp = client.post(f"/speakers/{second['speaker_id']}/merge-into/{first['speaker_id']}")
    assert resp.status_code == 200
    assert resp.json() == {"speaker_id": first["speaker_id"], "merged": True}

    # Re-running (source gone) is a harmless no-op.
    resp = client.post(f"/speakers/{second['speaker_id']}/merge-into/{first['speaker_id']}")
    assert resp.json()["merged"] is False


def test_merge_endpoint_unknown_target_404(client):
    first = identify(client, 1500).json()
    resp = client.post(f"/speakers/{first['speaker_id']}/merge-into/no-such-target")
    assert resp.status_code == 404


def test_merge_endpoint_named_source_409(client):
    first = identify(client, 1500).json()
    client.put(f"/speakers/{first['speaker_id']}/label", json={"label": "Alice"})
    second = identify(client, 1700, session="s2").json()

    resp = client.post(f"/speakers/{first['speaker_id']}/merge-into/{second['speaker_id']}")
    assert resp.status_code == 409


def test_compare_endpoint(client):
    a = client.post(
        "/enroll?role=user&name=A", content=pcm_of_ms(3000), headers=PCM_HEADERS
    ).json()
    b = client.post(
        "/enroll?role=user&name=B", content=pcm_of_ms(3100), headers=PCM_HEADERS
    ).json()

    resp = client.get(f"/speakers/{a['speaker_id']}/compare/{b['speaker_id']}")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["pool_sizes"] == [1, 1]
    assert stats["min_distance"] > 0

    assert client.get(f"/speakers/{a['speaker_id']}/compare/nobody").status_code == 404


def test_admin_import(client):
    payload = {
        "speakers": [
            {"id": "11111111-1111-1111-1111-111111111111", "name": "Alice", "role": "user"}
        ]
    }
    resp = client.post("/admin/import", json=payload)
    assert resp.status_code == 200
    assert resp.json() == {"imported": 1}

    speakers = client.get("/speakers").json()
    assert speakers[0]["id"] == "11111111-1111-1111-1111-111111111111"
    assert speakers[0]["provisional"] is False


def test_admin_import_validates_role(client):
    resp = client.post("/admin/import", json={"speakers": [{"id": "x", "role": "alien"}]})
    assert resp.status_code == 400
