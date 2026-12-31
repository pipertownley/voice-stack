"""Consistency checks across the places a tool has to be spelled right.

A tool only works if it is registered on the agent, the profile's allowed_tools
names it, and TOOLS.md tells the model it exists. All of those fail *silently*:
allowed_tools is an intersection, so a typo removes the capability without
error, and an undocumented tool is one the model never thinks to use.

The memory system shipped with a working /memories endpoint and no tool wired
to it. These are cheap and mechanical, and they cover that seam.

The tool definitions here are the real ones pydantic-ai generates from the
function signatures and docstrings, so a docstring that stops describing a
parameter shows up as a missing description, not as prose drift.
"""

import re
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest
import yaml
from pydantic_ai import ToolDefinition
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from config import AgentProfile
from tools import TOOL_NAMES, TOOLS, RunDeps, _unique_tool_names
from tools.relations import Relation

AGENTS_DIR = Path(__file__).resolve().parent.parent / "agents"
TOOLS_MD = AGENTS_DIR / "_shared" / "TOOLS.md"

# Snake_case tokens that appear in the prose but are not tools: the relation
# vocabulary the recall/remember tools expose as enum values (works_as,
# lives_in, ...). Derived from the schema so a new relation stays covered.
RELATION_VALUES = set(get_args(Relation))


async def offered_tools(agent, deps: RunDeps) -> list[ToolDefinition]:
    """The tool definitions the model is actually handed for this turn."""
    captured: list[ToolDefinition] = []

    async def capture(messages, info: AgentInfo) -> ModelResponse:
        captured.extend(info.function_tools)
        return ModelResponse(parts=[TextPart("ok")])

    await agent.run("[User]: hi", deps=deps, model=FunctionModel(capture))
    return captured


@pytest.fixture
def deps(tool_service, sample_profile: AgentProfile) -> RunDeps:
    return RunDeps(tools=tool_service, profile=sample_profile, speaker_id="spk-1", speaker_label="Unknown")


def test_tool_names_match_the_manifest() -> None:
    assert TOOL_NAMES == {tool.name for tool in TOOLS}
    assert len(TOOL_NAMES) == len(TOOLS)


def test_duplicate_tool_names_fail() -> None:
    duplicates = [SimpleNamespace(name="duplicate"), SimpleNamespace(name="duplicate")]

    with pytest.raises(ValueError, match="duplicate built-in tool name"):
        _unique_tool_names(duplicates)


async def test_every_tool_reaches_the_model(agent, deps):
    deps.profile.allowed_tools = None

    assert {t.name for t in await offered_tools(agent, deps)} == TOOL_NAMES


async def test_allowed_tools_narrows_what_is_offered(agent, deps):
    deps.profile.allowed_tools = ["get_current_time"]

    assert {t.name for t in await offered_tools(agent, deps)} == {"get_current_time"}


async def test_set_speaker_name_is_withdrawn_once_the_speaker_is_known(agent, deps):
    """A named speaker has nothing to save and must not be renamed."""
    deps.profile.allowed_tools = None
    deps.speaker_label = "Quillsworth"

    names = {t.name for t in await offered_tools(agent, deps)}

    assert "set_speaker_name" not in names
    assert "recall_topic" in names


@pytest.mark.parametrize("label", ["Unknown", None])
async def test_set_speaker_name_is_offered_when_the_speaker_is_not_known(agent, deps, label):
    deps.profile.allowed_tools = None
    deps.speaker_label = label

    assert "set_speaker_name" in {t.name for t in await offered_tools(agent, deps)}


async def test_every_tool_describes_itself_and_its_parameters(agent, deps):
    """The docstrings are wire format. An undescribed parameter is one the model
    has to guess at."""
    deps.profile.allowed_tools = None

    for tool in await offered_tools(agent, deps):
        assert tool.description, f"{tool.name} has no description"
        for name, schema in tool.parameters_json_schema.get("properties", {}).items():
            assert schema.get("description"), f"{tool.name}.{name} has no description"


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
