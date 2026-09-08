"""Session turns to pydantic-ai messages, and the system prompt that heads them."""

from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)

from config import AgentProfile


def build_instructions(profile: AgentProfile, today: str = "") -> str:
    """Assemble the system prompt: the date, then the profile's own prompt.

    Only the date rides here — it changes once a day, so it barely touches the
    prompt cache. Time of day never does: it busts the cache, and a timestamped
    message produces timestamped (spoken!) replies, because models mirror the
    format of what they are answering. get_current_time covers it on demand.
    """
    if today:
        return f"Today's date is {today}.\n\n{profile.prompt}"
    return profile.prompt


def build_history(turns: list[dict[str, Any]]) -> list[ModelMessage]:
    """Convert stored session turns into message history.

    Takes no memory service and injects no stored facts. The model reaches
    long-term memory only by calling recall_about_speaker. An absence is
    invisible, so it is stated here: adding a memory parameter to this
    signature would undo a deliberate design decision, not fill a gap.
    """
    messages: list[ModelMessage] = []
    for turn in turns:
        if turn.get("role") == "agent":
            parts: list[Any] = []
            if turn.get("reasoning"):
                parts.append(ThinkingPart(content=turn["reasoning"], id="reasoning_content"))
            parts.append(TextPart(content=turn["text"]))
            messages.append(ModelResponse(parts=parts))
        else:
            messages.append(
                ModelRequest(parts=[UserPromptPart(content=format_user_turn(turn))])
            )
    return messages


def format_user_turn(turn: dict[str, Any]) -> str:
    ts = turn.get("timestamp", "")
    prefix = f"[{ts}] " if ts else ""
    return f"{prefix}[{turn.get('speaker', 'Unknown')}]: {turn['text']}"


def build_prompt(speaker_label: str | None, text: str) -> str:
    """The current turn. No timestamp: the reply would imitate one out loud."""
    return f"[{speaker_label or 'Unknown'}]: {text}"
