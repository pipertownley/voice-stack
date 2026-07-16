import asyncio

import numpy as np
import pytest
from conftest import make_vector

from identity import IdentityService, NamedSourceMergeError, UnknownSpeakerError
from store import Store

SAMPLE_RATE = 16_000


def pcm_of_ms(ms: int) -> bytes:
    return b"\x00\x00" * (SAMPLE_RATE * ms // 1000)


def make_service(settings, vector_queue: list[np.ndarray]) -> IdentityService:
    """Service whose 'embedder' pops pre-baked vectors instead of running TitaNet."""

    async def embedder(_pcm: bytes) -> np.ndarray:
        return vector_queue.pop(0)

    return IdentityService(Store(settings.db_path), settings, embedder)


def blend(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """A vector `weight` of the way from a to b — for making near-miss and
    ambiguous voices at controllable distances."""
    v = (1 - weight) * a + weight * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def at_distance(base: np.ndarray, dist: float, seed: int) -> np.ndarray:
    """A unit vector at an exact cosine distance from `base`."""
    d = make_vector(seed)
    d = d - (d @ base) * base
    d = d / np.linalg.norm(d)
    cos = 1.0 - dist
    v = cos * base + np.sqrt(max(0.0, 1.0 - cos**2)) * d
    return (v / np.linalg.norm(v)).astype(np.float32)


def run(coro):
    return asyncio.run(coro)


# --- scenario: an unknown voice appears -----------------------------------

def test_unknown_voice_becomes_provisional(settings):
    service = make_service(settings, [make_vector(1)])
    result = run(service.identify(pcm_of_ms(1500), session_id="s1"))

    assert result.verdict == "new"
    assert result.provisional is True
    assert result.label is None
    assert result.accumulated is True  # first embedding always stored


def test_provisional_continues_across_turns(settings):
    voice = make_vector(1)
    service = make_service(settings, [voice, voice])

    first = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    second = run(service.identify(pcm_of_ms(1500), session_id="s1"))

    assert second.speaker_id == first.speaker_id
    assert second.verdict == "matched"
    assert second.provisional is True


def test_other_sessions_cannot_see_a_provisional(settings):
    voice = make_vector(1)
    service = make_service(settings, [voice, voice])

    first = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    other = run(service.identify(pcm_of_ms(1500), session_id="s2"))

    # Same voice, different session: the s1 provisional is private scratch
    # space, so s2 gets its own.
    assert other.speaker_id != first.speaker_id
    assert other.verdict == "new"


# --- scenario: a known person speaks ---------------------------------------

def test_known_speaker_matched_with_label(settings):
    voice = make_vector(1)
    service = make_service(settings, [voice, voice])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))

    result = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    assert result.verdict == "matched"
    assert result.speaker_id == enrolled.speaker_id
    assert result.label == "Piper"
    assert result.provisional is False
    assert result.accumulated is True


def test_short_utterance_matches_but_never_accumulates(settings):
    voice = make_vector(1)
    service = make_service(settings, [voice, voice])
    run(service.enroll("user", "Piper", pcm_of_ms(3000)))

    result = run(service.identify(pcm_of_ms(400), session_id="s1"))
    assert result.verdict == "matched"
    assert result.accumulated is False
    assert service.counts()[1] == 1  # pool did not grow


def test_agent_match_never_accumulates(settings):
    voice = make_vector(7)
    service = make_service(settings, [voice, voice])
    run(service.enroll("agent", "Fable", pcm_of_ms(3000)))

    result = run(service.identify(pcm_of_ms(3000), session_id="s1"))
    assert result.role == "agent"
    assert result.label == "Fable"
    assert result.accumulated is False


# --- scenario: continuity folds a near-miss --------------------------------

def test_near_miss_folds_into_permanent_hint(settings):
    piper = make_vector(1)
    # Exactly between the match threshold (0.4) and the permanent fold gate (0.5).
    drifted = at_distance(piper, 0.45, seed=60)
    service = make_service(settings, [piper, drifted])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))

    result = run(
        service.identify(pcm_of_ms(1500), session_id="s1", hint_id=enrolled.speaker_id)
    )
    assert result.verdict == "folded"
    assert result.speaker_id == enrolled.speaker_id
    assert result.label == "Piper"
    assert len(service._pool_vectors(enrolled.speaker_id)) == 2


def test_clearly_different_voice_refuses_permanent_fold(settings):
    """The guest scenario: a stranger mid-conversation must not be folded
    into the current (permanent) speaker, hint or no hint."""
    piper, stranger = make_vector(1), make_vector(2)
    service = make_service(settings, [piper, stranger])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))

    result = run(
        service.identify(pcm_of_ms(1500), session_id="s1", hint_id=enrolled.speaker_id)
    )
    assert result.verdict == "new"
    assert result.provisional is True
    assert result.speaker_id != enrolled.speaker_id
    # Piper's pool untouched.
    assert len(service._pool_vectors(enrolled.speaker_id)) == 1


def test_clearly_different_voice_gets_own_provisional_even_vs_provisional_hint(settings):
    """Two strangers in one session get two provisionals — the first
    stranger's pool must stay pure in case they're named later."""
    guest1, guest2 = make_vector(1), make_vector(2)
    service = make_service(settings, [guest1, guest2])

    first = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    second = run(
        service.identify(pcm_of_ms(1500), session_id="s1", hint_id=first.speaker_id)
    )
    assert second.speaker_id != first.speaker_id
    assert second.verdict == "new"


def test_moderate_drift_folds_into_provisional_hint(settings):
    voice = make_vector(1)
    # Outside the match threshold (0.4), inside the lenient gate (0.65).
    drifted = at_distance(voice, 0.55, seed=61)
    service = make_service(settings, [voice, drifted])

    first = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    second = run(
        service.identify(pcm_of_ms(1500), session_id="s1", hint_id=first.speaker_id)
    )
    assert second.speaker_id == first.speaker_id
    assert second.verdict == "folded"


# --- scenario: two similar permanent voices (the daughter case) -------------

def test_ambiguous_between_two_permanent_voices_stays_provisional(settings):
    piper = make_vector(1)
    daughter = blend(piper, make_vector(2), 0.3)  # a voice similar to piper's
    # An utterance almost exactly between them.
    between = blend(piper, daughter, 0.5)
    service = make_service(settings, [piper, daughter, between])
    p = run(service.enroll("user", "Piper", pcm_of_ms(3000)))
    d = run(service.enroll("user", "Maya", pcm_of_ms(3000)))

    result = run(service.identify(pcm_of_ms(1500), session_id="s1"))

    assert result.verdict == "ambiguous"
    assert result.provisional is True
    assert result.speaker_id not in (p.speaker_id, d.speaker_id)
    assert {c.speaker_id for c in result.candidates} >= {p.speaker_id, d.speaker_id}
    # Neither permanent pool was touched.
    assert len(service._pool_vectors(p.speaker_id)) == 1
    assert len(service._pool_vectors(d.speaker_id)) == 1


def test_clear_winner_is_not_ambiguous(settings):
    piper = make_vector(1)
    daughter = make_vector(2)  # far apart: no ambiguity
    service = make_service(settings, [piper, daughter, piper])
    p = run(service.enroll("user", "Piper", pcm_of_ms(3000)))
    run(service.enroll("user", "Maya", pcm_of_ms(3000)))

    result = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    assert result.verdict == "matched"
    assert result.speaker_id == p.speaker_id


# --- scenario: silent late resolution ---------------------------------------

def test_provisional_resolves_into_known_speaker_with_enough_evidence(settings):
    """Utterances that each individually miss Piper's pool, whose noise
    averages out: the pooled voiceprint lands confidently on Piper and the
    provisional silently resolves. The lenient fold gate is widened here so
    the independent-noise samples chain into one provisional — the subject
    under test is the resolution mechanism, not the gate value."""
    settings.provisional_fold_max_distance = 0.8
    piper = make_vector(1)
    # Each utterance exactly 0.45 from Piper, drifting in independent
    # directions — individually a miss, collectively unmistakably her.
    near = [at_distance(piper, 0.45, seed=100 + i) for i in range(4)]
    service = make_service(settings, [piper, *near])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))

    results = []
    prov_id = None
    for _ in range(4):
        r = run(service.identify(pcm_of_ms(1500), session_id="s1", hint_id=prov_id))
        results.append(r)
        prov_id = r.speaker_id
        if r.resolved_from:
            break

    resolved = [r for r in results if r.resolved_from]
    assert resolved, f"never resolved; verdicts: {[r.verdict for r in results]}"
    final = resolved[0]
    assert final.speaker_id == enrolled.speaker_id
    assert final.label == "Piper"
    # The provisional is gone; its pool moved to Piper.
    assert final.resolved_from not in {sid for sid, _ in service._index}


def test_resolution_requires_minimum_pool(settings):
    piper = make_vector(1)
    near = blend(piper, make_vector(10), 0.3)
    service = make_service(settings, [piper, near])
    run(service.enroll("user", "Piper", pcm_of_ms(3000)))

    first = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    # One sample is never enough to silently commit.
    assert first.resolved_from is None


# --- naming / merging / lifecycle -------------------------------------------

def test_naming_makes_provisional_permanent(settings):
    service = make_service(settings, [make_vector(1)])
    prov = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    assert prov.provisional is True

    run(service.set_label(prov.speaker_id, "Dave"))
    speaker = service.store.get_speaker(prov.speaker_id)
    assert speaker.provisional is False
    assert speaker.name == "Dave"


def test_label_collision_merges_into_canonical(settings):
    voice_a, voice_b = make_vector(1), make_vector(2)
    service = make_service(settings, [voice_a, voice_b, voice_a])

    first = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    run(service.set_label(first.speaker_id, "Alice"))
    second = run(service.identify(pcm_of_ms(1500), session_id="s2"))

    outcome = run(service.set_label(second.speaker_id, "Alice"))
    assert outcome.merged is True
    assert outcome.speaker_id == first.speaker_id

    result = run(service.identify(pcm_of_ms(1500), session_id="s3"))
    assert result.speaker_id == first.speaker_id
    assert result.label == "Alice"


def test_set_label_unknown_speaker_raises(settings):
    service = make_service(settings, [])
    with pytest.raises(UnknownSpeakerError):
        run(service.set_label("no-such-id", "Alice"))


def test_merge_semantics(settings):
    voices = [make_vector(1), make_vector(2), make_vector(3)]
    service = make_service(settings, voices)
    a = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    b = run(service.identify(pcm_of_ms(1500), session_id="s2"))
    c = run(service.identify(pcm_of_ms(1500), session_id="s3"))

    assert run(service.merge(b.speaker_id, a.speaker_id)) is True
    assert run(service.merge(b.speaker_id, a.speaker_id)) is False  # source gone
    with pytest.raises(UnknownSpeakerError):
        run(service.merge(a.speaker_id, "no-such-target"))

    run(service.set_label(a.speaker_id, "Alice"))
    with pytest.raises(NamedSourceMergeError):
        run(service.merge(a.speaker_id, c.speaker_id))


def test_provisional_ttl_purge(settings):
    service = make_service(settings, [make_vector(1), make_vector(2)])
    prov = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    named = run(service.identify(pcm_of_ms(1500), session_id="s2"))
    run(service.set_label(named.speaker_id, "Alice"))

    # Age both speakers well past the TTL.
    service.store.conn.execute(
        "UPDATE speakers SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-30 days')"
    )
    service.store.conn.commit()

    run(service.purge_once())

    assert service.store.get_speaker(prov.speaker_id) is None  # expired
    assert service.store.get_speaker(named.speaker_id) is not None  # permanent survives
    assert all(sid != prov.speaker_id for sid, _ in service._index)


def test_concurrent_identify_same_voice_creates_one_provisional(settings):
    voice = make_vector(1)

    async def go():
        service = make_service(settings, [voice, voice])
        return await asyncio.gather(
            service.identify(pcm_of_ms(1500), session_id="s1"),
            service.identify(pcm_of_ms(1500), session_id="s1"),
        )

    results = asyncio.run(go())
    assert len({r.speaker_id for r in results}) == 1


def test_import_reloads_index_and_is_permanent(settings):
    voice = make_vector(1)
    service = make_service(settings, [voice])
    run(
        service.import_speakers(
            [
                {
                    "id": "11111111-1111-1111-1111-111111111111",
                    "name": "Alice",
                    "role": "user",
                    "embeddings": [voice.tolist()],
                }
            ]
        )
    )
    result = run(service.identify(pcm_of_ms(1500), session_id="s1"))
    assert result.speaker_id == "11111111-1111-1111-1111-111111111111"
    assert result.label == "Alice"
    assert result.provisional is False


def test_compare_reports_pool_distances(settings):
    voice_a, voice_b = make_vector(1), make_vector(2)
    service = make_service(settings, [voice_a, voice_b])
    a = run(service.enroll("user", "A", pcm_of_ms(3000)))
    b = run(service.enroll("user", "B", pcm_of_ms(3000)))

    stats = service.compare(a.speaker_id, b.speaker_id)
    assert stats["pool_sizes"] == [1, 1]
    assert 0.0 < stats["min_distance"] <= stats["max_distance"]
    with pytest.raises(UnknownSpeakerError):
        service.compare(a.speaker_id, "nobody")


# --- scenario: the utterance is too short to be evidence -------------------
#
# Replays a real session. Every utterance >= 2.1s landed 0.10-0.39 from
# Piper's voiceprint; the two under 1.5s landed 0.52 and 0.77 and were
# mistaken for strangers, inventing two identities and splitting her
# memories across three ids. Short audio makes bad voiceprints, and an
# inflated distance is an artifact, not a second person.


def test_short_utterance_never_founds_an_identity(settings):
    """The 0.77 turn: 'That's perfect.' — 832ms, and suddenly a stranger."""
    piper = make_vector(1)
    service = make_service(settings, [piper, at_distance(piper, 0.77, seed=99)])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))
    before = len(service.store.load_speaker_meta())

    result = run(
        service.identify(pcm_of_ms(800), session_id="s1", hint_id=enrolled.speaker_id)
    )

    assert result.speaker_id == enrolled.speaker_id
    assert result.label == "Piper"
    assert result.verdict == "untrusted"
    assert result.provisional is False
    assert len(service.store.load_speaker_meta()) == before, "invented a speaker"


def test_short_utterance_leaves_no_trace_in_the_pool(settings):
    """An embedding we won't trust to grow a pool must not silently do so."""
    piper = make_vector(1)
    service = make_service(settings, [piper, at_distance(piper, 0.77, seed=99)])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))
    pool_before = len(service._pool_vectors(enrolled.speaker_id))

    run(service.identify(pcm_of_ms(800), session_id="s1", hint_id=enrolled.speaker_id))

    assert len(service._pool_vectors(enrolled.speaker_id)) == pool_before


@pytest.mark.parametrize("distance", [0.45, 0.52, 0.65, 0.77, 0.95])
def test_no_short_utterance_founds_an_identity_at_any_distance(settings, distance):
    """The invariant, stated as a property rather than an example: below the
    trust floor, the distance is meaningless, so no distance may create a
    speaker."""
    piper = make_vector(1)
    service = make_service(settings, [piper, at_distance(piper, distance, seed=7)])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))
    before = len(service.store.load_speaker_meta())

    result = run(
        service.identify(pcm_of_ms(999), session_id="s1", hint_id=enrolled.speaker_id)
    )

    assert len(service.store.load_speaker_meta()) == before
    assert result.accumulated is False
    assert result.speaker_id == enrolled.speaker_id


def test_long_utterance_from_a_stranger_still_splits(settings):
    """The conservative half must survive: given enough audio to trust, a
    genuinely different voice still gets its own identity."""
    piper = make_vector(1)
    service = make_service(settings, [piper, at_distance(piper, 0.9, seed=5)])
    enrolled = run(service.enroll("user", "Piper", pcm_of_ms(3000)))
    before = len(service.store.load_speaker_meta())

    result = run(
        service.identify(pcm_of_ms(4000), session_id="s1", hint_id=enrolled.speaker_id)
    )

    assert result.verdict == "new"
    assert result.provisional is True
    assert result.speaker_id != enrolled.speaker_id
    assert len(service.store.load_speaker_meta()) == before + 1


def test_short_utterance_with_no_hint_still_creates_a_provisional(settings):
    """Nobody to attribute it to: the documented carve-out still holds, since
    an identity with an empty pool could never match anything again."""
    service = make_service(settings, [make_vector(42)])
    before = len(service.store.load_speaker_meta())

    result = run(service.identify(pcm_of_ms(800), session_id="s1"))

    assert result.verdict == "new"
    assert result.provisional is True
    assert len(service.store.load_speaker_meta()) == before + 1
