"""Request models for the memory service HTTP API.

Models are permissive (extra fields ignored) so callers that still send
legacy fields — precomputed embeddings, scope — keep working while those
fields are simply dropped.
"""

from typing import Any

from pydantic import BaseModel


class TurnIn(BaseModel):
    role: str
    text: str = ""
    speaker_label: str | None = None
    reasoning: str | None = None
    created_at: str | None = None


class SaveTurnsRequest(BaseModel):
    session_id: str
    turns: list[TurnIn]


class SearchRequest(BaseModel):
    query: str
    limit: int = 10


class UpsertMemoryRequest(BaseModel):
    key: str
    content: Any
    category: str = "general"
