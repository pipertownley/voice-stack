# Where does session continuity end and identity begin?

Status: needs-info
Type: grilling

## Problem

Suspected wrong behavior around multi-speaker sessions and new speakers mid-
session. The boundary between two responsibilities is negotiated, not fixed:

- **session continuity** (audio-pipeline): tracks who was just talking, sends a
  `current_speaker` hint into each identify call, applies stickiness.
- **identity** (speaker-id): may honor the hint (fold a near-miss into the
  current speaker) or split it off as a new provisional.

The seam is a negotiation: the pipeline proposes, speaker-id disposes. Where the
line *should* sit is undecided, and the current placement may be producing wrong
attributions (a second speaker folded into the first, or one speaker split into
two) depending on thresholds and the hint.

## Status

Split into two on 2026-07-19:

- **2a — facts on the wrong person: DONE.** A per-turn `trusted` bit now rides
  from the identity verdict (`matched`/`new` trusted; `folded`/`ambiguous`/
  `untrusted` not) through pipeline → agent → memory, and the extraction sweep
  excludes untrusted turns from the transcript entirely. An untrusted attribution
  stays searchable but never crystallizes a fact — even on a confirmed speaker,
  which the permanence gate could not protect. Verified live (a confirmed
  speaker's untrusted turn formed no fact) and mutation-checked.

- **2b — new person never recognized: OPEN, needs a hands-on session.** This is
  identify policy — how eagerly to mint a new provisional vs fold a near-miss
  into the current speaker (`identity.py` branches 3/3b, thresholds). It's a
  tradeoff call plus real-voice tuning (the `/compare` tool exists for it), not
  a patch. Do it with real voices, not by guessing thresholds.
