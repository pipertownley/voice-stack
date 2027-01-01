"""A tool that fails must say so in a way the model cannot narrate past.

Measured against the live stack: given "Hi! My name is Probefellow" six times,
set_speaker_name failed three times, and once the model answered "Nice to meet
you, Probefellow!" anyway. The tool result was the string

    failed to set name: Client error '422 Unprocessable Entity' for url
    'http://audio-pipeline:3002/speakers/set-label'
    For more information check: https://developer.mozilla.org/...

which is prose the model is free to read as a hiccup worth glossing over, and
is protocol-identical to a success string. Nothing marks it as failure.

We cannot make a model honest. We can make the failure unmistakable and say
what to do about it, and we can stop logging it as routine. That is what these
pin. They do not pin model behavior — that is not ours to guarantee.

The HTTP-noise test is not cosmetic: this text reaches a *voice* agent, and a
model that mirrors its input can read an MDN URL out loud.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from tool_results import is_tool_error, tool_error
from tools.memory import MemoryToolService
from tools.set_speaker_name import PipelineService

pytestmark = pytest.mark.asyncio


@pytest.fixture
def failing_http() -> MagicMock:
    """An HTTP client that fails the way the live 422 failed."""
    client = MagicMock()
    client.post = AsyncMock(
        side_effect=Exception(
            "Client error '422 Unprocessable Entity' for url "
            "'http://audio-pipeline:3002/speakers/set-label'\n"
            "For more information check: "
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/422"
        )
    )
    return client


@pytest.fixture
def failing_tools(failing_http: MagicMock) -> dict:
    """Every tool call that can fail, already bound to a failing backend."""
    memory = MemoryToolService(http_client=failing_http, memory_url="http://memory")
    pipeline = PipelineService(http_client=failing_http, pipeline_url="http://pipeline")
    return {
        "set_speaker_name": lambda: pipeline.set_speaker_name("Probefellow", "spk-1"),
        "remember_about_speaker": lambda: memory.remember("spk-1", "works_as", "plumber"),
        "recall_topic": lambda: memory.recall_topic("the dog", "spk-1"),
    }


@pytest.mark.parametrize("tool", ["set_speaker_name", "remember_about_speaker", "recall_topic"])
async def test_failed_tool_result_is_marked_as_an_error(failing_tools, tool) -> None:
    """Failure must be detectable without reading the prose."""
    result = await failing_tools[tool]()

    assert is_tool_error(result), f"{tool} failure is indistinguishable from success: {result!r}"


@pytest.mark.parametrize("tool", ["set_speaker_name", "remember_about_speaker", "recall_topic"])
async def test_failed_tool_result_does_not_leak_http_noise(failing_tools, tool) -> None:
    """The model is driving a voice. It must never be handed a URL to read out."""
    result = await failing_tools[tool]()

    for noise in ("http://", "https://", "422", "mozilla", "Unprocessable"):
        assert noise not in result, f"{tool} handed the model speakable garbage: {result!r}"


@pytest.mark.parametrize("tool", ["set_speaker_name", "remember_about_speaker", "recall_topic"])
async def test_failed_tool_result_tells_the_model_not_to_claim_success(failing_tools, tool) -> None:
    """Marking failure is not enough — the result has to say what to do.

    This does not guarantee the model complies. It guarantees we asked.
    """
    result = (await failing_tools[tool]()).lower()

    assert "not" in result
    assert "tell the user" in result


async def test_successful_tool_result_is_not_marked(mock_http_client) -> None:
    """The marker must mean something — a success must not carry it."""
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json = MagicMock(return_value={"speaker_id": "spk-1", "merged": False})
    mock_http_client.post = AsyncMock(return_value=response)
    pipeline = PipelineService(http_client=mock_http_client, pipeline_url="http://pipeline")

    result = await pipeline.set_speaker_name("Piper", "spk-1")

    # set_speaker_name now returns a ToolResult; the model-facing text is .text.
    assert not is_tool_error(result.text)
    assert "Piper" in result.text


def test_tool_error_marker_survives_a_leading_newline() -> None:
    """is_tool_error is the seam every caller trusts; keep it from being fooled."""
    assert is_tool_error("\n  " + tool_error("saving the name"))
    assert not is_tool_error("the user said ERROR: out loud")
