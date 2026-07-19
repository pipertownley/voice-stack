# Attribution: an id-less user turn blackholes the agent's replies

Status: resolved
Type: task

## Resolution (2026-07-19)

Fixed in `attribute_turns`: an id-less user turn is dropped (no owner to key on)
but no longer resets `current_sid`, so the identified speaker's following turns
are kept instead of blackholed. Pinned by property tests over turn orderings
(id-less mid-stream, id-less first) and mutation-checked.

## Problem

`attribute_turns` (`agent/memory.py`) preserves a latent bug from the code it was
extracted from. When a user turn arrives with a missing `speaker_id`,
`current_sid` resets to `None`, so that user turn **and every agent reply that
follows it** are dropped until the next identified user turn. The user spoke, the
agent answered, and none of it is stored.

Reproduce:

    attribute_turns([
        {"role": "user", "text": "...", "speaker_id": None},
        {"role": "agent", "text": "the reply"},
    ])
    # => {}  — both turns silently dropped

## Why it is filed, not fixed

The extraction that created `attribute_turns` was deliberately behavior-preserving.
Fixing the drop rule is a behavior change and belongs in its own review, not folded
into a structural refactor. The current tests pin only the trusted rules (agent
reply follows the last user; a user owns their own turn) — the drop behavior is
intentionally NOT pinned, so it is not blessed as correct.

## What a real fix has to decide

- Where should an id-less user turn (and its replies) go — dropped, buffered, or
  attributed to a provisional speaker?
- Audit `attribute_turns` for other subtle cases: interleaved speakers, agent turns
  carrying a `speaker_id`, an empty transcript, back-to-back agent turns.

Do this as a focused correctness pass with property tests over turn orderings, not
a one-line patch.
