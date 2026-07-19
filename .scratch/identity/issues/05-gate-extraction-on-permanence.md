# Gate fact extraction on speaker permanence

Status: ready-for-human
Type: task

## Decision

A provisional speaker forms no typed facts. Turns still save (episodic, movable).
Extraction waits until the speaker id goes permanent — naming or resolution
triggers a backlog sweep. Facts form once, under a settled identity, or never
(provisional expires, nothing to clean up).

Closes leak 1 (an unconfirmed voice crystallizing facts under an unconfirmed id).
Composes with the existing merge: a provisional's turns stay un-extracted, merge
moves them to the canonical id, they extract there.

Does NOT close leak 2 (a brief second speaker absorbed into a confident speaker A
— facts land on A, who is permanent, so a permanence gate never fires). Leak 2 is
upstream in identify; see issue 04.

## Settled design

- **Permanence bit** — a persisted `confirmed` bool on the memory `Speaker` node,
  default false. The sweep extracts only confirmed speakers. Explicit-event, not
  inferred: no per-turn flag, no name proxy, no lag.
- **Pipeline owns the memory follow-through** for every identity change (already
  true for resolution). Its `set_speaker_label` handler:
  - named, no collision → memory `POST /speakers/{id}/confirm`
  - named, collision → memory `merge-into(merged_from, canonical)`
  - returns a structured `{canonical_id, merged}` to the agent.
- **Agent** uses that structured result only to reassign its own in-memory
  session history — drops the `"merged into"` prose parse (issue 02).
- **memory** — `confirm(id)` sets the bit and extracts the backlog; `merge-into`
  sets the target confirmed and extracts its moved backlog; the sweep's `backlog`
  is gated to confirmed speakers. `extract_for` stays ungated (explicit fast-track
  / probe); only the automatic sweep is gated.

Folds in issues 01 (naming merges memory) and 02 (structured, not prose).

## Verify (when built)

Live stack. Drive an unknown speaker through a conversation, confirm no facts form
while provisional; name them; confirm the backlog extracts under the canonical id
and the facts read back.

## Verify (when built)

Live stack. Drive an unknown speaker through a conversation, confirm no facts form
while provisional; name them; confirm the backlog extracts under the canonical id
and the facts read back.
