# voice-stack

Monorepo for the real-time voice pipeline.

## Services

| Service | Port | Description |
|---------|------|-------------|
| `memory` | 3000 | Long-term memory over Neo4j, keyed by speaker UUID: conversation turns plus a typed knowledge graph of what each speaker likes, does, and is. Talks to Neo4j directly; no wrapper library (memory-service/). |
| `speaker-id` | 3001 | Voice identity: hand it 16 kHz PCM, get back who is speaking. Owns embeddings (TitaNet), matching, enrollment, and merging (speaker-id-py). |
| `audio-pipeline` | 3002 | WebSocket entry point: VAD, Whisper ASR, session policy (speaker stickiness, echo drop), upstream sender, TTS egress. |
| `agent` | 3003 | The LLM and its tools: turns a transcript into a reply, forms memory from the conversation, and recalls it on demand (agent/). |
| `web-ui` | 8080 | Browser client for talking to the stack (web-ui/). |

## Quick start

Start the whole stack with Docker Compose:

```bash
docker compose up --build
```

This brings up Neo4j, memory, speaker-id, agent, audio-pipeline, and web-ui. Whisper and TTS are external services reached over the network (see `WHISPER_URL`/`TTS_URL`). The Neo4j browser is available at http://localhost:7474 for inspecting the memory graph.

The external TTS service defaults to `http://host.docker.internal:8000`. Override it in `docker-compose.yml` or via an `.env` file if your TTS is elsewhere:

```bash
TTS_URL=http://riptide.local:8000 docker compose up
```

## Local development

The repository is a Cargo workspace:

```bash
cargo build --workspace
cargo test --workspace
```

Run individual services locally (the memory service requires Neo4j):

```bash
cd memory-service
uvicorn main:app --port 3000

cd ../audio-pipeline
cargo run
```

Copy `.env.example` to `.env` and adjust values for local dev outside Compose.

## Project layout

```
voice-stack/
├── Cargo.toml                 # Workspace definition
├── docker-compose.yml         # Local dev / integration stack
├── memory-service/            # Memory service (Python, Neo4j direct)
│   ├── Dockerfile
│   ├── api.py                 # FastAPI routes
│   ├── memory.py              # Store operations over the graph
│   ├── graph.py               # Neo4j schema + Cypher
│   ├── extraction.py          # Passive fact extraction (DeepSeek)
│   ├── sweep.py               # Background extraction sweep
│   └── requirements.txt
├── speaker-id-py/             # Voice-identity service (Python)
│   ├── Dockerfile
│   ├── main.py                # FastAPI routes
│   ├── identity.py            # Matching, identify-or-create, merging
│   ├── store.py               # SQLite persistence (volume-mounted /data)
│   ├── model/                 # TitaNet embedder (NeMo)
│   └── requirements.txt
├── agent/                     # LLM + tools (Python)
├── web-ui/                    # Browser client (Python)
└── audio-pipeline/            # Real-time voice loop (Rust)
    └── Dockerfile
```

## Integration tests

With the Compose stack running:

```bash
cargo test --workspace
```

The workspace tests target the service URLs configured in `docker-compose.yml` when run inside the network. For local integration tests against Compose, run the tests from within the `audio-pipeline` container or expose the ports and point tests to `localhost`.
