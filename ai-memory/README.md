# ai-memory

Persistent storage for voice-stack — speaker memories, conversation history, and dreamed summaries, keyed by opaque speaker UUIDs.

Voice identity (speaker records, embedding pools, matching) lives in the `speaker-id` service; this service only follows its merges via the merge endpoint below.

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `SERVER_HOST` | `127.0.0.1` | Bind address |
| `SERVER_PORT` | `3000` | Port |
| `DATABASE_URL` | `postgres://postgres:postgres@localhost:5432/ai_memory` | Postgres connection string |
| `LOG_LEVEL` | `info` | Log level |

## API

### Speaker merge

```http
# Reassign one speaker's memories/turns/summary to another (after the
# voice-identity service merged them on a name collision)
POST /speakers/{source_id}/merge-into/{target_id}
```

### Facts

```http
# Store a fact (upsert)
POST /speakers/{speaker_id}/facts
{"key": "user_name", "value": "Piper"}

# Get a fact
GET /speakers/{speaker_id}/facts/user_name
→ {"value": "Piper"}

# List all facts
GET /speakers/{speaker_id}/facts
→ [{"key": "user_name", "value": "Piper"}, ...]
```

### Conversation Turns

```http
# Save turns
POST /speakers/{speaker_id}/turns
{"session_id": "...", "turns": [{"speaker_id": "...", "session_id": "...", "role": "user", "speaker_label": "Piper", "text": "hello"}]}

# Load recent turns
GET /speakers/{speaker_id}/turns?limit=50
→ [{"speaker_id": "...", "role": "user", "text": "hello", ...}]
```

### Health

```http
GET /health
→ {"status": "ok"}
```

## Data Model

`speaker_id` is an opaque UUID minted by the `speaker-id` service — no speakers table here.

```
speaker_memories
  id, speaker_id, key, content jsonb, category, agent_id, embedding vector(768), created_at, updated_at
  UNIQUE (speaker_id, COALESCE(agent_id, ''), key)

conversation_turns
  id, speaker_id, session_id, role, speaker_label, text, reasoning, embedding vector(768), created_at

speaker_summaries
  speaker_id (PK), summary, dreamed_at, dreamed_up_to
```

## Project Structure

```
ai-memory/
├── src/
│   ├── main.rs        # Entrypoint
│   ├── config.rs      # TOML + env var configuration
│   ├── error.rs       # AppError → HTTP response mapping
│   ├── router.rs      # Route definitions
│   ├── server.rs      # HTTP server with graceful shutdown
│   ├── state.rs       # Shared application state
│   ├── telemetry.rs   # Structured logging
│   ├── store/
│   │   └── mod.rs     # StorageBackend trait + PostgresStorage
│   └── handler/
│       ├── mod.rs
│       ├── health.rs   # GET /health
│       └── store.rs    # All endpoint handlers
```
