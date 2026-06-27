# ai-memory

A lightweight REST service for AI agent memory. Provides persistent storage with JSONB data, vector search via pgvector, and agent-scoped data isolation.

```
Agent ──X-Agent-Id──▶ ai-memory ────▶ PostgreSQL + pgvector
```

## Prerequisites

- PostgreSQL 15+ with [pgvector](https://github.com/pgvector/pgvector) extension
- Docker (for tests)

## Quick Start

```bash
# Start PostgreSQL with pgvector
docker run -d --name pgvector -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17

# Create the database
createdb ai_memory

# Start the service
cd ai-memory
cargo run
```

## Configuration

Settings from `config.toml` overridable by environment variables:

| Env Var | Default | Description |
|---------|---------|-------------|
| `SERVER_HOST` | `127.0.0.1` | Bind address |
| `SERVER_PORT` | `3000` | Port |
| `DATABASE_URL` | `postgres://postgres:postgres@localhost:5432/ai_memory` | Postgres connection string |
| `LOG_LEVEL` | `info` | Log level |
| `CONFIG_PATH` | `config.toml` | Config file path |

## API

All endpoints require `X-Agent-Id` header for agent isolation. Each agent has an independent namespace.

### Stores

```http
# Create a store
POST /stores
X-Agent-Id: agent-123
Content-Type: application/json

{"name": "conversations"}

# Create a store with vector embeddings
POST /stores
X-Agent-Id: agent-123
Content-Type: application/json

{"name": "voice_profiles", "embedding_dimensions": 128}

# Create a store with indexed fields (creates B-tree indexes on JSONB fields)
POST /stores
X-Agent-Id: agent-123
Content-Type: application/json

{"name": "conversations", "indexed_fields": ["user_id", "session_id"]}

# List stores for this agent
GET /stores
X-Agent-Id: agent-123

# Drop a store (deletes all data and the underlying table)
DELETE /stores/conversations
X-Agent-Id: agent-123
```

### Items

```http
# Insert an item
POST /stores/conversations/items
X-Agent-Id: agent-123
Content-Type: application/json

{"data": {"role": "user", "content": "Hello"}, "embedding": [0.1, 0.2, ...]}

# Query items with optional field filters
GET /stores/conversations/items?user_id=abc&limit=10
X-Agent-Id: agent-123

# Get item by ID
GET /stores/conversations/items/{uuid}
X-Agent-Id: agent-123

# Update item
PUT /stores/conversations/items/{uuid}
X-Agent-Id: agent-123
Content-Type: application/json

{"data": {"role": "user", "content": "Updated"}}

# Delete item
DELETE /stores/conversations/items/{uuid}
X-Agent-Id: agent-123

# Batch insert (atomic transaction)
POST /stores/conversations/items/batch
X-Agent-Id: agent-123
Content-Type: application/json

{"items": [{"data": {"seq": 1}}, {"data": {"seq": 2}}]}
```

### Vector Search

```http
# Semantic search by cosine distance
POST /stores/voice_profiles/search
X-Agent-Id: agent-123
Content-Type: application/json

{"embedding": [0.1, 0.2, ...], "limit": 5, "max_distance": 0.3}
```

Parameters:
- `embedding` — query vector (required, dimension must match store's `embedding_dimensions`)
- `limit` — max results (default: 10)
- `max_distance` — maximum cosine distance threshold for filtering (optional)

Response items include a `distance` field where 0 = identical, 2 = opposite.

### Health

```http
GET /health

→ 200 {"status": "ok"}
```

## Data Model

Each store creates a PostgreSQL table per agent:

```sql
CREATE TABLE store_{agent_id}_{store_name} (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    data JSONB NOT NULL DEFAULT '{}',
    embedding vector(n)  -- optional, created when embedding_dimensions is set
);
```

A metadata table `ai_memory_stores` tracks store configurations per agent.

## Testing

```bash
cargo test  # requires Docker for testcontainers
```

## Project Structure

```
ai-memory/
├── config.toml
├── .env.example
├── Cargo.toml
└── src/
    ├── main.rs              # Entrypoint
    ├── config.rs            # TOML + env var configuration
    ├── error.rs             # AppError → HTTP response mapping
    ├── router.rs            # Route definitions
    ├── server.rs            # HTTP server with graceful shutdown
    ├── state.rs             # Shared application state
    ├── telemetry.rs         # Structured logging
    ├── agent.rs             # AgentId extractor (X-Agent-Id header)
    ├── store/
    │   └── mod.rs           # StorageBackend trait + PostgresStorage + tests
    └── handler/
        ├── mod.rs
        ├── health.rs        # GET /health
        └── store.rs         # Store/item CRUD handlers + integration tests
```
