# speaker-id

Voice identity. Hand it 16 kHz PCM, get back who is speaking. Owns embeddings
(TitaNet), matching, enrollment, and merging. Port 3001.

It must produce a speaker UUID for every utterance — including ones too short,
too noisy, or from someone who has never spoken before. The design principle is
in the source and holds up under probing: **a wrong split costs a
re-introduction; a wrong merge is forever.** Every gate leans toward splitting.

## Permanent vs provisional

A speaker becomes *permanent* the moment somebody names it — via `/enroll`,
`PUT /speakers/{id}/label`, or `/admin/import`. Everything else is
*provisional*: session-scoped, disposable, deleted after `PROVISIONAL_TTL_DAYS`
(7) if nobody names it. Naming is the only transition, and it is one-way.

Provisionals are private to the session that created them: only permanent
speakers plus the current session's own provisional are scored at all. Verified —
the same voice under a different `X-Session-ID` gets a *second* provisional
rather than matching the first. Name it and it matches from any session.

## Why a pool, not one embedding

Each speaker owns a *pool* of embeddings, and matching is nearest-neighbor: the
distance to a speaker is the distance to their **closest** stored embedding.

The live store shows why. Piper's 20 real embeddings compared against themselves
average **0.441** apart, max **0.774** — both past the 0.4 match threshold. Per
embedding, the *nearest* pool-mate is 0.10–0.49 away while the *mean* distance to
the rest is 0.41–0.64. One person's own voiceprints are mostly too far apart to
match each other directly; only the nearest-neighbor rule keeps her recognizable.
(The centroid is used, but only for resolution and `/compare`.)

## How it decides

`POST /identify` runs these gates in order; first one that fires wins.

1. **Clear match to a permanent speaker.** Nearest permanent speaker closer than
   `MATCH_THRESHOLD` (0.4) *and* the runner-up at least `AMBIGUITY_MARGIN` (0.1)
   farther → `matched`.
2. **Ambiguous.** Same, but two permanent speakers sit within 0.1 of each other.
   Never guess: park the utterance on the session's provisional and return
   `candidates` → `ambiguous`. Neither permanent pool is touched.
3. **The session's own provisional keeps talking.** Closer than 0.4 → `matched`,
   `provisional: true`.
4. **Continuity fold.** No match, but `X-Current-Speaker` names a `user` who was
   just talking. Into a *provisional* needs < `PROVISIONAL_FOLD_MAX_DISTANCE`
   (0.65). Into a *permanent* pool is irreversible, so it needs
   < `CONFIRMED_FOLD_MAX_DISTANCE` (0.5) **and** no other permanent speaker
   within the margin → `folded`.
5. **Too short to mean anything.** Under `MIN_ACCUMULATION_MS` with a `user`
   hint → `untrusted`: attribute the turn to whoever was talking, write nothing.
6. **Otherwise** → `new` provisional.

Verified at controlled distances (3 s audio, no hint): 0.39 → `matched`, 0.41 →
`new`. With a permanent hint: 0.49 → `folded`, 0.6 → `new`. With a provisional
hint: 0.64 → `folded`, 0.7 → `new`. Sweeping between two permanent voices: gap
0.115 → `matched`, gap 0.077 → `ambiguous`.

### Silent resolution

A provisional pool can quietly become a known person. Once it holds 3+
embeddings its centroid is compared to permanent `user` speakers; if the nearest
is inside 0.4 with no rival inside the margin, the provisional merges away and
`resolved_from` carries its old id. Observed: four utterances each 0.45 from
Piper — individually all misses — resolved into her on turn 3, as the
independent noise averaged out of the centroid.

That floor is `RESOLUTION_MIN_POOL`, a module constant in `identity.py`: **not**
env-tunable, and not `POOL_MIN_SIZE` (also 3, unrelated — that one is retention).

## MIN_ACCUMULATION_MS

The trust floor (2000 ms). Crossing it changes two distinct things.

**It gates pool growth.** An exact match at 1999 ms returns `matched` with
`accumulated: false` and the pool does not grow; at 2000 ms it grows. A bad
voiceprint in a pool poisons nearest-neighbor matching forever.

**It gates founding an identity — but only when there's a hint.** A stranger at
distance 0.9 for 1999 ms *with* a `user` hint returns `untrusted` and creates no
speaker; at 2000 ms it creates one. This fixes a real incident: two sub-1.5 s
turns landed 0.52 and 0.77 from Piper, were read as strangers, and split her
memories across three ids. An inflated distance on short audio is an artifact,
not a second person.

The carve-out: with **no** hint (or an `agent` hint), a short utterance still
founds a provisional and stores its embedding — an identity with an empty pool
could never match again. Verified: 1999 ms, no hint, 0.9 away → `new`.

## Endpoints

| Endpoint | Notes |
|---|---|
| `POST /identify` | Raw PCM body, `Content-Type: audio/L16;rate=16000`. Headers `X-Session-ID` and `X-Current-Speaker` (the hint) are optional; both change the verdict. |
| `POST /enroll?role=&name=` | `role` is `user` or `agent`. Creates a permanent speaker, or grows an existing same-name/role one, keeping its id. |
| `PUT /speakers/{id}/label` | `{"label": "..."}`. Makes the speaker permanent. On a name collision, merges into the canonical speaker and returns `merged_from`. 404 if unknown. |
| `GET /speakers`, `GET /speakers/{id}` | id, name, role, provisional, created_at, pool_size. |
| `GET /speakers/{a}/compare/{b}` | min/mean/max cross-pool distance plus centroid distance. The tuning tool for close voices. 404 if either pool is empty. |
| `POST /speakers/{src}/merge-into/{dst}` | Admin fold. 404 unknown target; 409 if the source is *named*; `merged: false` if the source is already gone. |
| `GET /health` | `status`, `model`, `speakers`, `embeddings`. |
| `POST /admin/import` | Idempotent upsert by id; replaces pools wholesale. Imported speakers are permanent. |

`/identify` returns `speaker_id`, `role`, `label`, `verdict`, `provisional`,
`distance`, `accumulated`, `duration_ms`, `resolved_from`, `candidates`.
`distance` is `null` for `new` and `ambiguous`; `candidates` only appears on
`ambiguous`. Bad PCM is a 400 (wrong content type, wrong rate, empty body, odd
byte count); a failure inside identify is a 500 with `{"error": ...}`.

    curl -s localhost:3001/identify --data-binary @turn.pcm \
      -H 'Content-Type: audio/L16;rate=16000' -H 'X-Session-ID: s1'

## Tuning

| Var | Default | Lower means | Higher means |
|---|---|---|---|
| `MATCH_THRESHOLD` | 0.4 | Fewer false merges; more re-introductions | Fewer re-introductions; strangers absorbed into someone's identity |
| `AMBIGUITY_MARGIN` | 0.1 | Guesses between similar voices | More turns parked as `ambiguous` |
| `CONFIRMED_FOLD_MAX_DISTANCE` | 0.5 | Drifted utterances split off | Irreversible pollution of a permanent pool |
| `PROVISIONAL_FOLD_MAX_DISTANCE` | 0.65 | Provisionals fragment across a session | Two strangers share one provisional — which may get named later |
| `MIN_ACCUMULATION_MS` | 2000 | Bad voiceprints enter pools; short turns invent speakers | Pools grow slowly; more turns ride on the hint |
| `PROVISIONAL_TTL_DAYS` | 7 | Unnamed speakers vanish sooner | Cruft accumulates |
| `POOL_MIN_SIZE` | 3 | Pools can shrink further | Stale embeddings survive the window |
| `POOL_WINDOW_DAYS` | 30 | Pools track your voice as it changes | Old voiceprints linger |
| `PURGE_INTERVAL_SECONDS` | 3600 | — | — |
| `MODEL_NAME` | `titanet_large` | Changing it **wipes every stored embedding** at startup | |
| `DB_PATH` / `DEVICE` / `LOG_LEVEL` | `/data/voice_identity.db` / `cpu` / `info` | | |

Retention verified: a pool of 6 aged past the window (60 days) purges down to
exactly `POOL_MIN_SIZE` (3) and stops — the floor beats the window. The same 6
aged only 10 days lose nothing. Provisionals past their TTL are deleted; named
speakers survive.

## Gotchas

- **Agent voices compete for the match, and this bites.** Scoring doesn't filter
  by role, so an enrolled `agent` voice can win `matched` or be the runner-up
  that makes a real turn `ambiguous`. Watched live: a 4.2 s utterance scored
  0.230 to agent `general` and 0.243 to `spanish_female_01` — a 0.013 gap, inside
  the margin — so it came back `ambiguous` on a fresh provisional. Almost
  certainly TTS echo, not a person. It recurred a minute later.
- **A merge can put a foreign voice in a pool, permanently.** That provisional
  was then labeled `Piper` and merged into her pool, where it now sits **0.926**
  from its nearest pool-mate (every other member: 0.10–0.49) and 0.23 from the
  agent voices. The label path merges on request with no distance check, and
  nothing detects or reverses it. If a pool misbehaves, `compare` a speaker
  against itself and look for the outlier.
- **`accumulated` lies on `ambiguous`.** Hard-coded `true`, but if the session
  already has a provisional and the audio is under the trust floor, nothing is
  stored. Verified: 500 ms ambiguous turn, `accumulated: true`, pool stayed at 1.
  Every other verdict reports it honestly.
- **A cross-session hint is silently ignored.** `X-Current-Speaker` pointing at
  another session's provisional does nothing — that provisional isn't scored, so
  the fold sees distance ∞ and the voice becomes `new`. Hints only work for
  permanent speakers or the session's own provisional.
- **`/enroll` has no duration gate.** The trust floor applies to `/identify`
  only; a 50 ms enroll is accepted and stored. Enroll with real, long audio.
- **Single worker, by construction.** Matching is serialized behind an in-process
  asyncio lock over an in-memory index; a second worker would reintroduce
  duplicate-speaker races.
- **Changing `MODEL_NAME` or the embedding dim wipes all embeddings** at next
  startup, logging `model or dimension changed`. Speaker rows and names survive;
  every voiceprint is gone and everyone must re-enroll.

## Tests

    cd speaker-id-py && .venv/bin/python -m pytest tests/ -q

59 tests, no TitaNet required: `tests/test_identity.py` feeds pre-baked vectors
through the embedder seam, and `at_distance(base, d, seed)` builds a voice at an
exact cosine distance — which is how the thresholds above were checked.

**What that does not cover:** synthetic vectors say nothing about TitaNet or
embedding quality. The live-store distances are real, but whether these
thresholds are *right for real voices* — and how the service handles a real guest
or a second household speaker — is unverified here.
