"""Message assembly: what the model is shown, and what it is deliberately not."""

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)

from config import AgentProfile
from llm import build_history, build_instructions, build_prompt


def test_instructions_are_the_profile_prompt_when_no_date(sample_profile: AgentProfile):
    assert build_instructions(sample_profile, today="") == sample_profile.prompt


def test_instructions_put_the_date_above_the_prompt(sample_profile: AgentProfile):
    instructions = build_instructions(sample_profile, today="Monday, 2026-09-07")

    assert instructions.startswith("Today's date is Monday, 2026-09-07.")
    assert instructions.endswith(sample_profile.prompt)


def test_instructions_carry_no_time_of_day(sample_profile: AgentProfile):
    """Time of day busts the prompt cache, and a timestamped system message
    teaches the model to speak timestamps. If this starts failing, the agent
    has probably begun reading clock times out loud."""
    instructions = build_instructions(sample_profile, today="Monday, 2026-09-07")

    assert ":" not in instructions.splitlines()[0].removeprefix("Today's date is ")


def test_empty_history_is_empty():
    assert build_history([]) == []


def test_user_turns_carry_timestamp_and_speaker():
    messages = build_history(
        [{"role": "user", "text": "zorbulate the flange", "speaker": "Quillsworth",
          "timestamp": "2026-09-07 11:02"}]
    )

    assert len(messages) == 1
    assert isinstance(messages[0], ModelRequest)
    assert messages[0].parts[0].content == "[2026-09-07 11:02] [Quillsworth]: zorbulate the flange"


def test_user_turn_without_timestamp_has_no_empty_bracket():
    messages = build_history([{"role": "user", "text": "hello", "speaker": "Quillsworth"}])

    assert messages[0].parts[0].content == "[Quillsworth]: hello"


def test_agent_turns_are_never_timestamped():
    """The model imitates the shape of what it is answering. An assistant
    message with a timestamp prefix teaches it to speak one."""
    messages = build_history(
        [{"role": "agent", "text": "flange zorbulated", "timestamp": "2026-09-07 11:02"}]
    )

    assert isinstance(messages[0], ModelResponse)
    assert messages[0].parts == [TextPart(content="flange zorbulated")]


def test_agent_reasoning_replays_as_a_thinking_part():
    """DeepSeek 400s if reasoning_content is dropped from a follow-up request
    after a tool call, so stored reasoning has to go back as a ThinkingPart."""
    messages = build_history(
        [{"role": "agent", "text": "flange zorbulated", "reasoning": "consider the flange"}]
    )

    assert [type(p) for p in messages[0].parts] == [ThinkingPart, TextPart]
    assert messages[0].parts[0].content == "consider the flange"


def test_history_alternates_requests_and_responses():
    messages = build_history(
        [
            {"role": "user", "text": "one", "speaker": "Quillsworth"},
            {"role": "agent", "text": "two"},
            {"role": "user", "text": "three", "speaker": "Quillsworth"},
        ]
    )

    assert [type(m) for m in messages] == [ModelRequest, ModelResponse, ModelRequest]


def test_history_never_reaches_for_memory():
    """build_history takes no memory service and injects no stored facts. Facts
    reach the model only when it calls recall_about_speaker. An absence is
    invisible, so it is asserted: a memory parameter appearing in this signature
    would undo a deliberate design decision, not fill a gap."""
    import inspect

    params = set(inspect.signature(build_history).parameters)

    assert params == {"turns"}


@pytest.mark.parametrize("label,expected", [("Quillsworth", "[Quillsworth]: hi"), (None, "[Unknown]: hi")])
def test_prompt_prefixes_the_speaker(label, expected):
    assert build_prompt(label, "hi") == expected


def test_user_prompt_part_is_what_lands_in_history():
    messages = build_history([{"role": "user", "text": "hi", "speaker": "Quillsworth"}])

    assert isinstance(messages[0].parts[0], UserPromptPart)
