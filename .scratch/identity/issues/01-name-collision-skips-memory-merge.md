# Naming a speaker into a collision never merges the memory graph

Status: resolved
Type: task

## Resolution (2026-07-18)

Over-stated. The pipeline's `set_speaker_label` handler already calls memory
`merge-into` on a collision (`audio-pipeline/src/router.rs`). The real gap was
*plain* naming (no collision): nothing told memory the speaker became permanent.
Fixed in the extraction-gate work (issue 05) — the handler now calls memory
`confirm` on plain naming and `merge-into` on collision, and memory's merge now
confirms + extracts the moved backlog. Left below for the record.

## Original problem (partly wrong)

Two paths merge two speaker ids into one, and they follow through differently.

- **Identify-time resolution** (voice continuity concludes a provisional is a
  known person): the pipeline calls `memory.merge_speakers` so the memory graph
  follows the canonical id (`audio-pipeline/src/session/mod.rs:565-588`).
- **Name-collision merge** (the speaker is named, and the name already belongs to
  a known speaker): speaker-id merges the voice pools and returns the canonical
  id; the agent reassigns *in-memory session* turns
  (`agent/api.py:66-82`) — but nothing calls memory-service `/merge-into`.

So a provisional who talked for a while (accumulating turns and swept facts under
their provisional id) and is then named into an existing speaker leaves those
turns and facts orphaned under the dead id. The name takes; the memories do not
follow.

## Decide

- Who owns "a speaker-id merge must fan out to memory" — the pipeline (as it
  already does for resolution) or the agent? Ideally one path, both triggers.
- Confirm with a live probe: name a provisional into a collision, then read the
  canonical speaker's facts back from the graph.
