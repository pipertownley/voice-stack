# voice-stack

Five services around a real-time voice loop: `audio-pipeline` (Rust; VAD, ASR,
TTS, orchestration), `agent` (Python; LLM + tools), `memory-service` (Python;
Neo4j long-term memory), `speaker-id-py` (Python; TitaNet voice identity), and
`web-ui`. Everything runs under `docker compose`.

## How work gets verified here

Almost all of the risk in this project lives in the seams — between services,
between our code and a library, between a prompt and the tool registry — and
almost none of it lives inside a single function. Test strategy has to match
that, because the default one does not.

**A change to memory or identity is not done until a real conversation has been
driven through the live stack and the resulting graph inspected.** Not tests
passing. Not a typecheck. A real turn in, and the actual nodes read back out.
This rule exists because a memory migration once shipped with a green suite, a
confident commit message, and no ability to store anything at all — every test
passed, and the system had never held a conversation. The first live test found
it in five minutes.

You can drive the agent without audio:

    curl -s localhost:3003/ -H 'Content-Type: application/json' -d '{
      "session_id":"probe","speaker_id":"<uuid>","speaker_label":"Piper",
      "transcript":{"text":"I work as a plumber."}}'

Then read the graph back with `cypher-shell` and confirm the node exists.

## Mocks

**A fake may only encode behavior you have personally observed.** If you have
not watched the real dependency do the thing, you do not know what to fake, and
the fake will encode your guess. That is not a hypothetical failure mode; it is
the one that produced the bug above. The fixture said `add_message = AsyncMock()`
and the tests asserted we called it correctly. We did. It just doesn't do what
we thought — it extracts entities and never facts — and no mock-based test can
ever discover that, because the bug isn't in our code.

So:

- Mocks are fine for *our* dispatch logic — grouping, branching, argument
  shaping. They genuinely catch typos, dropped kwargs, and broken routing.
  Keep them. They're fast.
- Mocks are never evidence about a dependency. Every belief about what a
  library or service *does* needs one un-faked test. See
  `memory-service/tests/test_contract.py`, which runs against real Neo4j and
  pins the beliefs — including the surprising one, that saving turns extracts
  no facts.
- When a test pins a surprise, say so in the docstring and say what a future
  failure means. A later library upgrade that starts extracting facts should
  make someone think, not delete the assertion.

## Writing tests

Before trusting a new test, break the code and watch it fail. A test you have
never seen fail is not yet known to be a test. The suites here have been
mutation-checked this way; keep that up.

State invariants as invariants. `speaker-id-py` had its rule written in a
docstring — short audio is untrustworthy — and violated it fifteen lines later
by founding an identity on exactly such an embedding. Prose can't fail. A
parametrized property test over the range can.

## Ordering, when a dependency is involved

You cannot write the test first if you don't yet know what the dependency does —
test-first assumes you know the expected output, and against an unfamiliar
library you'd just be encoding a guess. So: **probe reality first** (ten minutes
calling the real thing and printing what comes back), *then* write the test that
pins what you saw, then implement. The test becomes a record of an observation
instead of a record of a belief.

For pure logic — cosine math, tool filtering, session state — there's no
dependency and no ambiguity. Normal test-first is right there.

## Commit messages

Don't describe behavior you haven't watched happen. Green suites generate
fluent, confident prose about capabilities that don't exist.

## Memory model, and what belongs to whom

`neo4j-agent-memory` is built for one agent remembering one user. Its own
example is `add_preference(category="food", preference="I love Italian")` with
no user at all, and its `get_context(query)` is graph-wide. We have a household
of speakers. Every scar in this service lives on that seam, and the mistake to
avoid is reading its limitations as our bugs — they are a dependency doing its
own job somewhere else.

Where speaker data lives, and why:

Everything about a speaker lives on the speaker, in `User.attributes`:

```json
{"name": "Piper", "works_as": "SRE", "preferences": {"hobbies": ["fishing"]}}
```

Facts replace (people change jobs); preferences append within a category
(fishing does not cancel woodworking). `upsert_user` REPLACES this dict rather
than merging, so every write must read-modify-write or it erases the name.

**The library's `facts` and `preferences` are both unused, deliberately.** Both
model the *statement* as a shared node, and a statement about a person is not a
world fact:

- **facts** are subject-predicate-object triples scoped to nobody, where
  `add_fact` overwrites only when the new confidence beats the old — right for
  knowledge asserted by competing sources, useless for a profile. We always send
  1.0, nothing beats 1.0, and every correction vanished. Storing profiles there
  also meant inventing a fake `speaker:<uuid>` subject to fake the scoping.
- **preferences** dedup on category + similarity across the whole graph with no
  user filter (`multi_tenant=True` only raises when the kwarg is omitted). Two
  housemates who both like fishing get one node with two owners — sharing the
  `SUPERSEDED_BY` edge, the confidence, the validity window. One of them losing
  interest would retire fishing for the other. "Fishing" is a thing in the
  world and can be shared; "likes fishing" is a fact about a person and cannot.

Don't go back to either. Both are pinned in `tests/test_contract.py`.

The surprise worth knowing: **saving turns extracts entities, and nothing else.**
Entity extraction is the library's product; we never read the entity graph, so it
is invisible to recall. Nothing about a speaker is stored unless the agent calls
`remember_about_speaker` — and measured, it often doesn't.

**Test data here must be text no human would say.** While preferences were shared
nodes, a contract test storing `("hobbies", "fishing")` became a co-owner of a
real speaker's preference and its purge erased it. The shared-node hazard is gone,
but plausible test data against a live graph is a bad habit regardless.

Recall is on demand in both directions. Nothing is auto-injected: the agent's
`build_messages` assembles the system prompt, history, and the current turn, and
never touches memory. Facts reach the model only when it calls
`recall_about_speaker`, which is the single production caller of the `/context`
endpoint. Read that path before describing it — the two halves used to share the
name `build_context` across two services, which is exactly how this gets
explained wrong.
