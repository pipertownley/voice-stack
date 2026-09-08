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
the one that produced the bug above. Back when this service wrapped a library,
the fixture said `add_message = AsyncMock()` and the tests asserted we called it
correctly. We did. It just didn't do what we thought — it extracted entities and
never facts — and no mock-based test could ever discover that, because the bug
wasn't in our code.

So:

- Mocks are fine for *our* dispatch logic — grouping, branching, argument
  shaping. They genuinely catch typos, dropped kwargs, and broken routing.
  Keep them. They're fast.
- Mocks are never evidence about a dependency. Every belief about what a
  library or service *does* needs one un-faked test. See
  `memory-service/tests/test_contract.py`, which runs against real Neo4j, ollama,
  and DeepSeek and pins the beliefs — including that saving turns and running the
  extraction sweep *forms* typed facts (the version that wrapped a library pinned
  the opposite, that saving turns extracted nothing recallable).
- When a test pins a surprise, say so in the docstring and say what a future
  failure means. A model or prompt change that stops extraction forming facts
  should make someone think, not delete the assertion.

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

`memory-service` talks to Neo4j directly — no object-graph library between us and
the database. An earlier version wrapped `neo4j-agent-memory`, which modelled
facts and preferences as shared world nodes scoped to nobody; a household of
speakers lives on exactly that seam, and reading the library's limitations as our
bugs cost real time. It is gone. The scars it left are why the model looks the way
it does — don't reintroduce a wrapper to "simplify."

The shape: speakers are nodes, the things they relate to are nodes shared across
the household, and the relationship carries the meaning.

    (:Speaker {id, name})-[:ENJOYS|WORKS_AS|LIVES_IN|...]->(:Entity {key, name, kind})
    (:Speaker)-[:HAS_TURN]->(:Turn {text, embedding, extracted})

- One `Entity {name:"fishing", kind:"activity"}` node, and each speaker with their
  own `ENJOYS` edge to it. Two housemates who both fish are two edges into one
  node, so one losing interest drops only their edge. "Fishing" is a thing in the
  world and is shared; "likes fishing" is a fact about a person and is not — that
  distinction is the whole reason for the shape, and why a single JSON blob on the
  speaker (the interim design between the library and this) could not express it
  either.
- Relations are a closed set (`schema.py`), interpolated into Cypher by name, so
  nothing outside that set may reach the query — the extractor's output is
  validated first. Single-valued relations (`WORKS_AS`, `LIVES_IN`) replace, so
  corrections take; the rest accumulate. A name is the one singular,
  non-relational thing — a property on the speaker, set via `PUT /name`.
- Turns carry embeddings and are searched through a native Neo4j vector index.
  That is episodic recall, kept from the old design; the typed graph is new.

How memory forms — and the surprise, now inverted. The old service ran LLM
extraction into a shape recall never read, so **saving a fact-dense turn stored
nothing recallable** unless the agent explicitly called `remember_about_speaker`,
which measured, it often didn't. Now a **background sweep** (`sweep.py`) extracts
typed edges from each speaker's un-extracted turns once they go quiet or the
backlog grows — one DeepSeek call per burst, off the request path. Memory forms
from the conversation on its own; the explicit `remember` tool / `POST /assert`
path is a fast-track, not the only way in. `tests/test_contract.py` pins that
saving turns and sweeping *forms* typed facts — the exact inverse of the belief
the old contract test pinned, and if a model change breaks it, memory silently
stops forming.

Recall is on demand, never auto-injected: the agent's `llm/history.py` assembles
the system prompt, history, and the current turn, and never touches memory. Facts
reach the model only when it calls `recall_about_speaker`, the single production
caller of the `/context` endpoint.

**Test data here must be text no human would say.** These tests share the real
graph, and plausible values against a live database is a bad habit — cleanup is a
`DETACH DELETE` of the speaker, so nothing shared is at risk now, but keep it up.

## Agent skills

### Issue tracker

Issues and specs live as markdown files under `.scratch/<feature>/` (no git remote;
local-markdown workflow). See `docs/agents/issue-tracker.md`.

### Domain docs

Multi-context — a root `CONTEXT-MAP.md` points at a per-service `CONTEXT.md`
(one per bounded service). See `docs/agents/domain.md`.
