import os

from log_config import configure_logging

configure_logging("memory-service")

SERVER_PORT = int(os.environ.get("SERVER_PORT", "3000"))

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://neo4j:7687")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

# Embeddings: called straight against ollama's /api/embeddings. We watched
# this endpoint return {"embedding": [768 floats]} for nomic-embed-text; the
# vector index is pinned to that dimension and cosine similarity.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://riptide.local:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIMENSIONS = int(os.environ.get("EMBEDDING_DIMENSIONS", "768"))

# Extraction LLM: DeepSeek's OpenAI-compatible chat API, called directly with
# httpx. No litellm, no provider-abstraction layer — one endpoint, one key.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-v4-flash")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "") or os.environ.get("MEMORY_LLM_API_KEY", "")

# Extraction cadence. Memory forms from a background sweep over saved turns,
# never on the request path. A speaker's un-extracted turns are processed once
# they have gone quiet (the topic is done) or the backlog gets large (a long
# conversation should not hoard everything until it ends).
EXTRACTION_ENABLED = os.environ.get("EXTRACTION_ENABLED", "true").lower() == "true"
EXTRACTION_IDLE_SECONDS = float(os.environ.get("EXTRACTION_IDLE_SECONDS", "60"))
EXTRACTION_MAX_BACKLOG = int(os.environ.get("EXTRACTION_MAX_BACKLOG", "20"))
EXTRACTION_SWEEP_INTERVAL_SECONDS = float(
    os.environ.get("EXTRACTION_SWEEP_INTERVAL_SECONDS", "30")
)
