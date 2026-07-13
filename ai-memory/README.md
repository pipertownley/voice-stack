# ai-memory

Persistent storage for voice-stack — speaker identity, voice embeddings, facts, and conversation history.

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `SERVER_HOST` | `127.0.0.1` | Bind address |
| `SERVER_PORT` | `3000` | Port |
| `DATABASE_URL` | `postgres://postgres:postgres@localhost:5432/ai_memory` | Postgres connection string |
| `LOG_LEVEL` | `info` | Log level |
| `EMBEDDING_POOL_MIN_SIZE` | `3` | Min embeddings per speaker retained on purge |
| `EMBEDDING_POOL_WINDOW_DAYS` | `30` | Embedding retention window |

## API

### Speakers

```http
# Upsert a speaker (dedup by name+role)
POST /speakers
{"name": "aiden", "role": "agent"}
→ {"speaker_id": "..."}

# Create anonymous user speaker
POST /speakers/user
→ {"speaker_id": "..."}

# Get speaker by ID
GET /speakers/{speaker_id}
→ {"id": "...", "name": "Piper", "role": "user", "created_at": "..."}

# Set speaker name
PUT /speakers/{speaker_id}/name
{"name": "Piper"}
```

### Voice Embeddings

```http
# Add embedding to speaker pool
POST /speakers/{speaker_id}/embeddings
{"embedding": [0.1, 0.2, ...]}

# Pool search (cosine distance, closest first)
POST /embeddings/search
{"embedding": [...], "limit": 3, "max_distance": 0.4}
→ [{"speaker_id": "...", "speaker_name": "Piper", "speaker_role": "user", "distance": 0.12, "embedding_id": "..."}]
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

```
speakers
  id, name, role, created_at
  UNIQUE (name, role)

voice_embeddings
  id, speaker_id → speakers(id), embedding vector(192), created_at

speaker_facts
  id, speaker_id → speakers(id), key, value, created_at
  UNIQUE (speaker_id, key)

conversation_turns
  id, speaker_id → speakers(id), session_id, role, speaker_label, text, reasoning, created_at
```

## Project Structure

```
ai-memory/
├── src/
│   ├── main.rs        # Entrypoint + purge spawn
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
