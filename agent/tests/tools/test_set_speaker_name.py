from tool_results import ToolResult
from tools.set_speaker_name import set_speaker_name


async def test_set_speaker_name_splits_text_from_bookkeeping(deps, ctx):
    """pipeline returns a ToolResult; the model may only see its text. The
    canonical id after a merge rides ToolReturn.metadata, which pydantic-ai
    keeps out of the tool message."""

    async def set_name(name, speaker_id=None):
        return ToolResult(text="speaker named: Quillsworth", meta={"canonical_id": "canon-1"})

    deps.tools.pipeline.set_speaker_name = set_name

    result = await set_speaker_name(ctx, name="Quillsworth")

    assert result.return_value == "speaker named: Quillsworth"
    assert result.metadata == {"canonical_id": "canon-1"}


async def test_set_speaker_name_passes_a_plain_string_straight_through(deps, ctx):
    async def set_name(name, speaker_id=None):
        return "no speaker to name"

    deps.tools.pipeline.set_speaker_name = set_name

    assert await set_speaker_name(ctx, name="Quillsworth") == "no speaker to name"
