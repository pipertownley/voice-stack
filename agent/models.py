from pydantic import BaseModel


class HealthResponse(BaseModel):
    text: str


class SegmentPayload(BaseModel):
    session_id: str
    transcript: dict
    speaker_id: str
    speaker_label: str | None = None
    # Whether the identity attribution is confident enough to form durable facts.
    # Defaults true so a probe that omits it behaves as before; the pipeline sets
    # it from the identity verdict (a near-miss fold / ambiguous / too-short
    # attribution arrives false and never crystallizes a fact onto this speaker).
    trusted: bool = True


class CloseSessionPayload(BaseModel):
    """Only the session id. /close shared SegmentPayload once, which made a
    bare {"session_id": "x"} a 422 and demanded a speaker_id and a transcript
    that the endpoint never read. Extra fields are still accepted, so a caller
    that sends a whole segment keeps working."""

    session_id: str


class AgentResponse(BaseModel):
    text: str
    thinking: str | None = None
    tool_calls: list[dict] | None = None


class ProfileSummary(BaseModel):
    id: str
    name: str
    description: str
    is_default: bool
    voice: str | None
    allowed_tools: list[str] | None
    allowed_skills: list[str]
    allowed_mcps: list[str]


class ProfileDetail(ProfileSummary):
    prompt: str
    model: str | None
    temperature: float | None
    max_tokens: int | None
    thinking: bool | None
    reasoning_effort: str | None
