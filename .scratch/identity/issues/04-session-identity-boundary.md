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

Under active design discussion — do not implement against this yet. Capturing
the question so the discussion has a home. Fill in the concrete failure
scenarios as they surface in that conversation.
