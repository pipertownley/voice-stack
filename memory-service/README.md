# memory-service (`ai-memory`)

Long-term memory for the voice stack, keyed by speaker UUID. It wraps
`neo4j-agent-memory==0.5.0` over Neo4j and exposes a small HTTP API on port
3000: save conversation turns, search them, write profile attributes and
preferences, and assemble the context block the agent recalls on demand.

## Read this first: the library is built for a different shape

`neo4j-agent-memory` is designed for **one agent remembering one user**. Its own
example is `add_preference(category="food", preference="I love Italian")` with no
user at all, and its `get_context(query)` is graph-wide. We have a household of
speakers.

Every awkward thing in this service lives on that seam. The library is not
buggy — it is doing its job somewhere else. Read its limitations as constraints,
not as defects to patch here. That confusion cost a full day: seven workarounds
were proposed before anyone asked why the library was fighting us.

What that means in practice:

- Reads are assembled by hand, because `get_context()` would blend household
  members.
- **The library's facts and preferences are both unused.** Both model the
  *statement* as a shared node. "Fishing" is a thing in the world and can be
  shared; "likes fishing" is a fact about a person and cannot.
- Everything about a speaker lives in `User.attributes`, which is genuinely
  per-speaker — properties on the person, not nodes floating in a world graph.

## The thing that surprises everyone

**Saving a turn stores no facts and no preferences.** The service configures LLM
extraction, so it is natural to assume a turn dense with personal detail
populates long-term memory. It does not. Extraction produces `Entity` nodes
only, and `/context` never reads entities — so extraction is invisible to recall
by design.

```bash
curl -s -X POST localhost:3000/speakers/probe/turns -H 'Content-Type: application/json' \
  -d '{"session_id":"s","turns":[{"role":"user","speaker_label":"Q",
       "text":"My name is Quentin Marsh, I work as a plumber in Portland and I love kayaking on the Willamette."}]}'
curl -s localhost:3000/speakers/probe/context   # => {"context":""}
```

Three `Entity` nodes, zero profile data, empty context. The turn said "my name is
Quentin Marsh" and the service does not know his name. Profiles and preferences
are **explicit-write only**, via `POST /memories` — what the agent's
`remember_about_speaker` tool calls. If the agent never calls it, nothing about
the speaker is ever stored.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | `{"status":"ok"}`; runs `RETURN 1` against Neo4j. |
| `POST` | `/speakers/{id}/turns` | `{session_id, turns:[{role, text, speaker_label?, reasoning?}]}` → `{"saved":n}`. |
| `POST` | `/speakers/{id}/turns/search` | `{query, limit}` → `[{role, speaker_label, text, created_at}]`. |
| `GET` | `/speakers/{id}/context?query=` | → `{"context": "<prose block>"}`. |
| `POST` | `/speakers/{id}/memories` | `{key, content, category}` → `{"status":"ok"}`. |
| `POST` | `/speakers/{src}/merge-into/{dst}` | Moves attributes and turns to dst; deletes src. Facts: dst wins conflicts. Preferences: union. |

Unknown speakers are not an error: `/context` returns `{"context":""}` and search
`[]`, both 200. Search is speaker-scoped and thresholded — one speaker's query
never returns another's turns, and an unrelated query returns nothing rather than
a weak top-k. `role: "agent"` is stored as `assistant` and returned as `"agent"`.

**`/memories` routes on `category`:** `preference` appends to that category's
list; anything else sets a profile fact named by `key`. Both live in the
speaker's attributes. The one alias is `user_name`, stored as `name` —
audio-pipeline posts `user_name` after a set-label (`router.rs`), and `/context`
reads it back as `name`.

**`/context` reads two things**: the User's attributes (name, facts, and
preferences alike) and — only with `?query=` — semantically matched past turns.
The name gets its own sentence and the rest are listed:

```
The speaker's name is Rosa.

Known facts about the speaker:
- works_as: marine biologist

Speaker preferences:
- [music] loves vintage synthesizers
```

## Gotchas that will cost you a day

**`upsert_user` REPLACES the attributes dict; it does not merge.** Writing
`{"works_as": "plumber"}` onto a user holding `{"name": "Rosa"}` leaves exactly
`{"works_as": "plumber"}` — the name is gone. Every write must read-modify-write.
This is why `merge_speakers` merges attributes in Python: a Cypher `coalesce`
takes one side whole and would drop a provisional speaker's profile the moment
they were named.

**Don't reach for `add_preference`.** It matches on category + similarity across
the *whole graph* with no user filter (`multi_tenant=True` only raises when the
`user_identifier` kwarg is omitted), so two speakers who both like fishing get
**one node with two owners** — sharing its `SUPERSEDED_BY` edge, confidence and
validity window. One housemate losing interest would retire fishing for the
other. It is the same category error as facts: the statement is the node, and a
statement about a person isn't shareable.

This bit for real. A contract test storing `("hobbies", "fishing")` — text a real
speaker also held — never created its own node. It became a co-owner of theirs,
and its purge erased a real person's preference. **Test data here must be text no
human would ever say**, even now that the hazard is gone.

**Preferences append; nothing corrects them.** `drink: tea` then `drink: coffee`
gives both, contradiction included. That is right for `[hobbies] fishing` and
`[hobbies] woodworking` and wrong for a correction, and the model can't reliably
tell those apart. Storing the same value twice is a no-op.

**Profile facts, by contrast, replace** — last write wins, no embedding involved,
so corrections work even when the embedder is down.

**Extraction is asynchronous and lands after the response.** The `Message` node
is queryable within a second, but `POST /turns` took ~11–16s in every observed
call, and the `MENTIONS`/`Entity` edges appeared a second or two *after* the 200
came back — so a read immediately following a successful save can miss them.
There is no HTTP way to wait; `wait_for_extraction()` is an in-process library
call available to the contract tests, not to callers. It is also an LLM, and not
repeatable: "I moved to Portland last spring" extracted only `last spring` and
skipped Portland entirely, minutes after the same stack extracted Portland from
another turn.

**`Entity` nodes are global**, deduped by name, shared across speakers, and
reachable only from `Message` via `MENTIONS`. Nothing reads them.

## Graph shape

From real data, not from source:

```
(:User {identifier, attributes_json, id, created_at})
   -[:HAS_CONVERSATION]-> (:Conversation {session_id: "<session>::<speaker_id>"})
        -[:HAS_MESSAGE]->   (:Message {role, content, embedding, metadata, timestamp})
        -[:FIRST_MESSAGE]-> (:Message)      (:Message) -[:NEXT_MESSAGE]-> (:Message)

(:Message) -[:MENTIONS]-> (:Entity:Person:Individual | :Entity:Location:City | ...)
```

Everything about a speaker is a property on `User`, not a node:

```json
{"name": "Rosa", "works_as": "marine biologist",
 "preferences": {"music": ["loves vintage synthesizers"]}}
```

No `Fact` and no `Preference` nodes are written.

A voice-stack session can hold several speakers, but a library `Conversation`
carries exactly one user — so each speaker gets its own conversation per
session, hence the `<session>::<speaker_id>` key. Entity labels are multi-level
and LLM-chosen: `Entity` plus a category plus a subtype (`Entity:Location:City`,
`Entity:Object:Product`).

## Running and verifying

Comes up with the stack via `docker compose up --build`; the Neo4j browser is at
http://localhost:7474. It needs Neo4j, an embedding model
(`ollama/nomic-embed-text` at `OLLAMA_URL`) and an extraction LLM
(`MEMORY_LLM_MODEL` + `MEMORY_LLM_API_KEY`).

The contract tests are the ones that matter — real Neo4j, no fakes, pinning the
beliefs above including the surprising ones. `tests/test_api.py` runs against a
MagicMock and can only confirm we call the library the way we meant to; that gap
is what shipped a memory system that silently stored nothing for a whole
conversation.

```bash
docker compose exec -T ai-memory pip install -q -r requirements-dev.txt   # pytest is not in the image
docker compose exec -T ai-memory python -m pytest tests/test_contract.py -v   # 7 passed
```

To check a live instance end to end, write a profile attribute, correct it, and
read it back — the correction is the part that used to be impossible:

```bash
curl -s -X POST localhost:3000/speakers/probe/memories -H 'Content-Type: application/json' \
  -d '{"key":"works_as","content":"baker","category":"fact"}'
curl -s -X POST localhost:3000/speakers/probe/memories -H 'Content-Type: application/json' \
  -d '{"key":"works_as","content":"sommelier","category":"fact"}'
curl -s localhost:3000/speakers/probe/context
# => {"context":"Known facts about the speaker:\n- works_as: sommelier"}
```

When probing a real graph, namespace the speaker id and use values no human would
say. Cleanup is now just `DETACH DELETE` of the speaker — everything about them
goes with them, which is the point.
