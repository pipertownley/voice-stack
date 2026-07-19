# The agent→memory-service turn payload is never tested for real

Status: resolved
Type: task

## Resolution (2026-07-19)

`reasoning` decided: stop sending it. It had no consumer in memory (recall never
surfaces it), so the agent no longer puts it on the wire and it's dropped from
`TurnIn`. It stays in the agent's in-process session history, where the LLM does
re-read it. The seam is now pinned by an un-faked round-trip contract test:
the agent's exact wire shape posted to the real HTTP API against real Neo4j,
read back with its fields. Verified on the live stack.

## Problem

Nothing verifies that the payload `agent` builds in `save_conversation_turns`
actually lands in the graph the way it's meant to. The agent-side tests are
mocks — they assert what we *send*, never what the memory-service *does* with it.
Per the repo's own rule (`CLAUDE.md`: "every belief about what a service does needs
one un-faked test"), this seam is unpinned.

It already hides a dead field: the agent sends `reasoning` on every turn,
`TurnIn` (`memory-service/models.py`) accepts it, and `graph.save_turn`
(`memory-service/graph.py`) never stores it. A mock test even asserted
`reasoning == "greet"` and passed green — testing a value that goes nowhere. That
assertion has been removed; the underlying question has not been answered.

## Decide

- `reasoning`: is it meant to be stored (bug — persist it) or not (dead code —
  stop sending it)? Pick one.
- Add one un-faked round-trip test in the agent suite (or memory-service contract
  suite) that posts a real conversation through a live memory-service and reads the
  turns back — so the agent↔memory payload contract is pinned once, for real.
- Use test data no human would say — that suite shares the real graph.
