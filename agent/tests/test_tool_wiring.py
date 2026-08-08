"""Consistency checks across the four places a tool has to be spelled right.

A tool only works if its schema is in TOOLS, a callable is in the tool map,
the profile's allowed_tools names it, and TOOLS.md tells the model it
exists. Three of those four fail *silently*: allowed_tools is an
intersection, so a typo removes the capability without error; a schema with
no callable only explodes when the model calls it; and an undocumented tool
is one the model never thinks to use.

The memory system shipped with a working /memories endpoint and no tool
wired to it. These are cheap and mechanical, and they cover that seam.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from notes import NotesService
from tools import TOOLS, ToolService
from web_tools import WebService

AGENTS_DIR = Path(__file__).resolve().parent.parent / "agents"
TOOLS_MD = AGENTS_DIR / "_shared" / "TOOLS.md"

TOOL_NAMES = {t["function"]["name"] for t in TOOLS}

# Snake_case tokens that appear in the prose but are not tools: the relation
# vocabulary the recall/remember tools expose as enum values (works_as,
# lives_in, ...). Derived from the schemas so a new relation stays covered.
RELATION_VALUES = {
    v
    for t in TOOLS
    for prop in t["function"]["parameters"].get("properties", {}).values()
    for v in prop.get("enum", [])
}


@pytest.fixture
def tool_service_for_wiring(tmp_path) -> ToolService:
    return ToolService(
        memory_service=MagicMock(),
        pipeline_service=MagicMock(),
        web_service=WebService(),
        notes_service=NotesService(tmp_path / "notes"),
    )


def test_every_tool_has_a_callable(tool_service_for_wiring) -> None:
    tool_map = tool_service_for_wiring.make_tool_map("spk-1", None)

    missing = TOOL_NAMES - set(tool_map)
    assert not missing, f"tools with a schema but no implementation: {missing}"


def test_no_callable_without_a_schema(tool_service_for_wiring) -> None:
    tool_map = tool_service_for_wiring.make_tool_map("spk-1", None)

    orphaned = set(tool_map) - TOOL_NAMES
    assert not orphaned, f"callables the model can never reach: {orphaned}"


@pytest.mark.parametrize("speaker_label", ["Unknown", "Piper", None])
def test_executable_tools_match_advertised_tools(
    tool_service_for_wiring, sample_profile, speaker_label
) -> None:
    """Filtering what the model is *offered* means nothing if the executor
    will still run whatever it names. A live model called a withdrawn
    set_speaker_name and it executed, so this is pinned rather than assumed.
    """
    advertised = {
        t["function"]["name"]
        for t in tool_service_for_wiring.get_profile_tools(sample_profile, speaker_label)
    }
    executable = set(
        tool_service_for_wiring.make_tool_map("spk-1", sample_profile, speaker_label)
    )

    assert executable == advertised


def test_disallowed_tool_cannot_execute(tool_service_for_wiring, sample_profile) -> None:
    """allowed_tools must be enforced, not advisory."""
    sample_profile.allowed_tools = ["get_current_time"]

    tool_map = tool_service_for_wiring.make_tool_map("spk-1", sample_profile)

    assert set(tool_map) == {"get_current_time"}
    assert "remember_about_speaker" not in tool_map


@pytest.mark.parametrize(
    "profile_path", sorted(AGENTS_DIR.glob("*/agent.yaml")), ids=lambda p: p.parent.name
)
def test_profile_allowed_tools_all_exist(profile_path: Path) -> None:
    """A typo here silently drops the tool instead of failing."""
    allowed = yaml.safe_load(profile_path.read_text()).get("allowed_tools")
    if allowed is None:
        pytest.skip("profile allows all tools")

    unknown = set(allowed) - TOOL_NAMES
    assert not unknown, f"{profile_path.parent.name} allows tools that don't exist: {unknown}"


def test_every_tool_is_documented() -> None:
    """A tool the prompt never mentions is a tool the model won't call."""
    prose = TOOLS_MD.read_text()

    undocumented = {name for name in TOOL_NAMES if name not in prose}
    assert not undocumented, f"tools missing from TOOLS.md: {undocumented}"


def test_prompt_names_only_real_tools() -> None:
    """The prompt must not promise a tool that doesn't exist."""
    prose = TOOLS_MD.read_text()
    mentioned = set(re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", prose))

    unknown = mentioned - TOOL_NAMES - RELATION_VALUES
    assert not unknown, f"TOOLS.md names things that are not tools: {unknown}"
