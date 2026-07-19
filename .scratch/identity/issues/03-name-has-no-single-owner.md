# The speaker's name has three homes and no single owner

Status: needs-triage
Type: task

## Problem

To understand "how does the assistant know a speaker's name" you cross three
services:

- **speaker-id** holds the label and is the write authority (`set_label`).
- **memory** never receives the name; `graph.get_name` re-derives it from the
  most recent labelled turn.
- the **agent** tool writes it via the pipeline.

Consequences of the derive-from-turns choice (commit 3c99d96, deliberate): after
a rename, memory's `get_name` only catches up when the speaker next speaks; a
speaker named but silent since keeps the old derived name in recall.

## Note

Not obviously a bug — the derive-from-turns shape was chosen on purpose and has
real benefits (rename lands on next utterance, merges carry no name field). This
is downstream of D (the session/identity boundary); revisit after D settles.
Filed so the scatter is recorded, not re-discovered cold.
