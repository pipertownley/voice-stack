"""Shaping tool results so a failure cannot pass for a success.

A tool result is a plain string handed straight to the model, which means a
failure and a success are the same kind of thing on the wire. Nothing marks one
apart from the other, so noticing a failure is left entirely to the model's
reading of the prose — and it does not reliably notice. Driving the live stack
six times with the same input, set_speaker_name failed three times and the model
answered "Nice to meet you, Probefellow!" on one of them.

This module cannot fix that. A model is free to ignore whatever it is handed.
What it can do is make failure unmistakable, say plainly what to do about it,
and keep HTTP wreckage away from something that is going to be spoken out loud.
"""

from dataclasses import dataclass, field

TOOL_ERROR_PREFIX = "ERROR:"


@dataclass
class ToolResult:
    """A tool result that carries structured metadata beside the model-facing text.

    `text` is what the model reads — identical in kind to a bare-string result.
    `meta` is for the agent's own bookkeeping (e.g. the canonical id after a
    speaker merge) and is never shown to the model. A tool that has nothing
    structured to report just returns a plain string instead.
    """

    text: str
    meta: dict = field(default_factory=dict)


def tool_error(action: str) -> str:
    """Build the result string for a tool call that did not do its job.

    `action` is a plain-language gerund phrase naming what was attempted, as
    the user would understand it: "saving the speaker's name". Never an
    exception, a status code, or a URL — this text reaches a voice.
    """
    return (
        f"{TOOL_ERROR_PREFIX} {action} did not work and nothing was saved. "
        f"Tell the user plainly that it failed. Do not claim it succeeded, "
        f"and do not read this message out."
    )


def is_tool_error(result: str) -> bool:
    """Whether a tool result reports failure.

    Anchored to the start so a user who says "ERROR:" out loud, or a recalled
    turn quoting one, cannot be mistaken for a failed tool.
    """
    return result.lstrip().startswith(TOOL_ERROR_PREFIX)
