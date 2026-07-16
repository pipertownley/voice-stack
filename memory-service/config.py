import os

from log_config import configure_logging

configure_logging("memory-service")

SERVER_PORT = int(os.environ.get("SERVER_PORT", "3000"))
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://neo4j:7687")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")

# Provider strings resolved by neo4j-agent-memory's from_provider();
# both route through LiteLLM.
MEMORY_EMBEDDING_MODEL = os.environ.get("MEMORY_EMBEDDING_MODEL", "ollama/nomic-embed-text")
MEMORY_EMBEDDING_DIMENSIONS = int(os.environ.get("MEMORY_EMBEDDING_DIMENSIONS", "768"))
MEMORY_LLM_MODEL = os.environ.get("MEMORY_LLM_MODEL", "deepseek/deepseek-v4-flash")
MEMORY_LLM_API_KEY = os.environ.get("MEMORY_LLM_API_KEY", "")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://riptide.local:11434")
