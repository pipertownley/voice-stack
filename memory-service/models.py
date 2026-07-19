"""Request models for the memory service HTTP API.

Permissive (extra fields ignored) so a caller sending a field this version
doesn't use — a leftover from the old model — is not rejected for it.
"""

from pydantic import BaseModel


class TurnIn(BaseModel):
    role: str
    text: str = ""
    speaker_label: str | None = None
    # Whether this turn's speaker attribution is confident enough to form facts.
    # Defaults true; the pipeline sends false for a near-miss / ambiguous /
    # too-short attribution, and the extraction sweep skips those turns.
    trusted: bool = True
    created_at: str | None = None


class SaveTurnsRequest(BaseModel):
    session_id: str
    turns: list[TurnIn]


class SearchRequest(BaseModel):
    query: str
    limit: int = 10


class AssertRequest(BaseModel):
    """Explicit write: the agent asserts one typed fact about the speaker."""

    relation: str
    object: str
    kind: str = "thing"
