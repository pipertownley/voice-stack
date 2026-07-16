# voice-stack

Monorepo for the real-time voice pipeline.

## Services

| Service | Port | Description |
|---------|------|-------------|
| `ai-memory` | 3000 | Memory service backed by neo4j-agent-memory: conversation turns, facts, and preferences in a Neo4j knowledge graph, keyed by speaker UUID (memory-service/). |
| `speaker-id` | 3001 | Voice identity: hand it 16 kHz PCM, get back who is speaking. Owns embeddings (TitaNet), matching, enrollment, and merging (speaker-id-py). |
| `audio-pipeline` | 3002 | WebSocket entry point: VAD, Whisper ASR, session policy (speaker stickiness, echo drop), upstream sender, TTS egress. |

## Quick start

Start the whole stack with Docker Compose:

```bash
docker compose up --build
```

This brings up Neo4j, ai-memory (memory-service), speaker-id, docker-whisper, and audio-pipeline. The Neo4j browser is available at http://localhost:7474 for inspecting the memory graph.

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
├── memory-service/            # Memory service (Python, neo4j-agent-memory)
│   ├── Dockerfile
│   ├── api.py                 # FastAPI routes
│   ├── memory.py              # Per-speaker operations on the memory graph
│   └── requirements.txt
├── speaker-id-py/             # Voice-identity service (Python)
│   ├── Dockerfile
│   ├── main.py                # FastAPI routes
│   ├── identity.py            # Matching, identify-or-create, merging
│   ├── store.py               # SQLite persistence (volume-mounted /data)
│   ├── model/                 # TitaNet embedder (NeMo)
│   └── requirements.txt
└── audio-pipeline/
    └── Dockerfile
```

## Integration tests

With the Compose stack running:

```bash
cargo test --workspace
```

The workspace tests target the service URLs configured in `docker-compose.yml` when run inside the network. For local integration tests against Compose, run the tests from within the `audio-pipeline` container or expose the ports and point tests to `localhost`.
