# The identity loop — current-state map

Traced 2026-07-18. Where each boundary in the speaker-identity loop currently
sits, and the fuzzy/broken spots. Current state only — not a design, not intent.
The design questions (especially D) are open.

## The loop, stage by stage

1. **Voice → identity** — `speaker-id`. Owns embeddings, cosine matching,
   thresholds, the provisional/permanent split, merging. Leans toward splitting
   ("a wrong merge is forever"). Returns `SpeakerMatch{id, role, label,
   provisional, resolved_from}`. Permanence comes only from naming or enrollment.

2. **Echo drop** — `audio-pipeline` session. The agent's own voice is enrolled in
   speaker-id as `role: Agent`. Every segment is identified; `role == Agent` is
   dropped as echo (`audio-pipeline/src/session/mod.rs:550`). Echo policy is the
   pipeline's; identity is speaker-id's. Well-defined.

3. **Identity → turn → agent** — `audio-pipeline` → `agent`. Pipeline stamps the
   resolved identity onto the turn body: `{session_id, speaker_id, speaker_label,
   transcript.text}`. Label present when named, absent ("Unknown User") while
   provisional.

4. **Unknown speaker → name** — `agent`. Model calls `set_speaker_name` →
   `agent/pipeline.py` → audio-pipeline `/speakers/set-label` →
   `speaker-id.set_label`. Naming makes a speaker permanent; a name collision
   merges the voice pools in speaker-id.

5. **Memory attribution** — `memory`. Turns keyed on `speaker_id`
   (`attribute_turns`). The name is never sent to memory; `graph.get_name`
   re-derives it from the most recent labelled turn.

## Fuzzy / broken boundaries

- **A — two merge triggers, only one reaches memory.** Identify-time resolution
  merges the memory graph (`session/mod.rs:578`). Name-collision merge reassigns
  in-memory session turns in the agent but never calls memory-service
  `/merge-into` — a named provisional's turns/facts orphan under the dead id.
  See `issues/01`.
- **B — a merge id crosses the seam as English.** The agent parses
  `"merged into {id})"` out of a human-readable tool return (`api.py:71` ←
  `pipeline.py:36`). See `issues/02`.
- **C — the name has three homes.** speaker-id (authority), memory (re-derived
  from turn labels), agent tool (writer). Memory is never told; `get_name`
  catches up only when the speaker next speaks. See `issues/03`.
- **D — the session ↔ identity line.** Where session continuity ends and identity
  begins is negotiated (pipeline sends a `current_speaker` hint, speaker-id may
  honor or split). Suspected wrong behavior. Under active design discussion —
  see `issues/04`.
