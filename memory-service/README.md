# memory-service (`memory`)

Long-term memory for the voice stack, keyed by speaker UUID. A small HTTP API on
port 3000 over Neo4j: save conversation turns, search them, form a typed
knowledge graph from what speakers say, and assemble the context the agent
recalls on demand.

No object-graph library sits between this service and Neo4j. It talks to the
`neo4j` driver directly, embeds turns through ollama, and extracts facts through
DeepSeek — both plain HTTP. An earlier version wrapped `neo4j-agent-memory`,
which modelled facts and preferences as shared world nodes with no per-person
scoping; a household of speakers lives on exactly that seam, so the model here is
built for it instead.

## The model

**Speakers are nodes. The things they relate to are also nodes, shared across
the household. The relationship carries the meaning.** A person who fishes is
`(:Speaker)-[:ENJOYS]->(:Activity {name:"fishing"})`. The activity is one shared
node; the edge is per-speaker. Two housemates who both fish are two `ENJOYS`
edges into one `Activity` — so one losing interest (dropping their edge) leaves
the other's untouched. That is the shape a JSON profile blob could not express.

```
(:Speaker {id, name, created_at})
   -[:HAS_TURN]->  (:Turn {id, text, role, embedding, session_id, ts, extracted})
   -[:ENJOYS | :DISLIKES | :INTERESTED_IN | :KNOWS | :HAS
      | :WORKS_AS | :LIVES_IN {since, confidence, source_turn}]->
                   (:Entity {key, name, kind})
```

- **Relations are a closed set** (`schema.py`). Single-valued ones (`WORKS_AS`,
  `LIVES_IN`) replace on a new assertion — one job at a time, so corrections
  take. The rest accumulate.
- **Entities are shared and deduped** on `key` (`kind:name`, lowercased), so
  "Fishing" and "fishing" are one node.
- **Turns carry their embedding** and are searched through a native Neo4j vector
  index (768-dim, cosine — `nomic-embed-text`). This is episodic memory.

## How memory forms: a background sweep

Nothing about a speaker is written on the request path except the turn itself.
A background sweep (`sweep.py`) reads each speaker's un-extracted turns and, once
they have gone quiet (`EXTRACTION_IDLE_SECONDS`) or piled past a cap
(`EXTRACTION_MAX_BACKLOG`), runs **one** DeepSeek extraction over the whole
batch and writes the typed edges it finds. One call per conversational burst,
not per turn — cheaper, and the model sees enough context to resolve "it"/"that".

This inverts the old surprise. The previous service also ran extraction, but
into a shape recall never read, so saving a fact-dense turn stored nothing
recallable. Here extraction *is* how the graph fills in. The agent can also
assert something immediately via `POST /assert`, but the sweep is the default and
the safety net. `tests/test_contract.py` pins that saving turns and sweeping
forms typed facts — if a model change ever breaks that, memory silently stops
forming, and that test is what makes it loud.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | `{"status":"ok"}`; runs `RETURN 1` against Neo4j. |
| `POST` | `/speakers/{id}/turns` | `{session_id, turns:[{role, text, speaker_label?}]}` → `{"saved":n}`. Embeds and stores each turn. |
| `POST` | `/speakers/{id}/turns/search` | `{query, limit}` → `[{role, speaker_label, text, created_at}]`. Vector search, speaker-scoped. |
| `GET` | `/speakers/{id}/context?query=` | → `{"context": "<prose block>"}`. Name + location always; with `query`, the facts whose entity matches that topic plus query-matched turns. |
| `PUT` | `/speakers/{id}/name` | `{name}` → `{"status":"ok"}`. A name is a property on the speaker. |
| `POST` | `/speakers/{id}/assert` | `{relation, object, kind?}` → `{"status":"ok"}`. One typed edge; `kind` is inferred from the relation if omitted. |
| `POST` | `/speakers/{id}/extract` | Force the sweep for one speaker now, ahead of the idle window. Exists for probes. |
| `POST` | `/speakers/{src}/merge-into/{dst}` | Rewire src's turns and edges onto dst, then delete src. Single-valued facts: dst wins. Name: dst keeps its own, else adopts src's. |

Unknown speakers are not an error: `/context` returns `{"context":""}` and search
`[]`, both 200. `role: "agent"` is stored and returned as `"agent"`.

`/context` is topic-scoped. It always returns the speaker's name and their
location (`LIVES_IN` is ambient — it colors any conversation). Everything else is
gated on `?query=`: the query runs against a full-text index over entity names,
and only the speaker's own facts whose entity matches come back, alongside
semantically matched past turns. No topic, no accumulating facts; and never
another person — recall walks out from the speaker and stops there.

With `?query=synth`:

```
The speaker's name is Rosa.

Known about the speaker:
- lives in monterey
- enjoys vintage synthesizers
```

The same call with no query returns only the name and `lives in monterey`. The
marine-biology job and any other hobby stay put until the conversation is about
them.

## Configuration

- `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` — the graph.
- `OLLAMA_URL` / `EMBEDDING_MODEL` (`nomic-embed-text`) / `EMBEDDING_DIMENSIONS`
  (768) — embeddings. A dimension mismatch fails the turn write loudly, not
  silently at recall time.
- `LLM_BASE_URL` (`https://api.deepseek.com/v1`) / `LLM_MODEL` / `LLM_API_KEY` —
  extraction.
- `EXTRACTION_ENABLED` / `EXTRACTION_IDLE_SECONDS` (60) / `EXTRACTION_MAX_BACKLOG`
  (20) / `EXTRACTION_SWEEP_INTERVAL_SECONDS` (30) — the sweep cadence.

## Running and verifying

Comes up with the stack via `docker compose up --build`; the Neo4j browser is at
http://localhost:7474. It needs Neo4j, the embedding model at `OLLAMA_URL`, and
the extraction LLM.

The contract tests are the ones that matter — real Neo4j, real ollama, real
DeepSeek, no fakes, pinning the beliefs above. `tests/test_api.py` runs against
fakes and can only confirm we call our own pieces the way we meant to.

```bash
docker compose exec -T memory pip install -q -r requirements-dev.txt   # pytest is not in the image
docker compose exec -T memory python -m pytest tests/ -v
```

To check a live instance end to end, save a fact-dense turn, force extraction,
and read it back — using values no real housemate would say:

```bash
SID=probe-$(uuidgen)
curl -s localhost:3000/speakers/$SID/turns -H 'Content-Type: application/json' \
  -d '{"session_id":"s","turns":[{"role":"user","speaker_label":"Q",
       "text":"I earn my living as a lighthouse keeper and I love competitive whistling."}]}'
curl -s -X POST localhost:3000/speakers/$SID/extract    # => {"statements":2}
curl -s "localhost:3000/speakers/$SID/context?query=whistling"
# => {"context":"Known about the speaker:\n- enjoys competitive whistling\n..."}
# The job does not appear here — it is not the topic. Ask ?query=lighthouse for that.
```

Cleanup is a `DETACH DELETE` of the speaker and their turns; nothing about a
person is a shared node, so nothing else is touched:

```cypher
MATCH (s:Speaker {id:'<id>'}) OPTIONAL MATCH (s)-[:HAS_TURN]->(t:Turn) DETACH DELETE s, t;
MATCH (e:Entity) WHERE e.key IS NOT NULL AND NOT ()-->(e) DELETE e;
```
