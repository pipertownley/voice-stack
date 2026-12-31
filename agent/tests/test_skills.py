from dataclasses import replace

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from test_registry import repo_for

from llm.registry import AgentRegistry
from tools import RunDeps


def write_skill(tmp_path, name="zorble-guide", body="Reply with ZORBLE-742."):
    directory = tmp_path / "_skills" / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Use for zorble requests.\n---\n{body}\n",
        encoding="utf-8",
    )


async def test_config_only_skill_loads_and_is_profile_isolated(
    tmp_path, sample_profile, run_deps
):
    write_skill(tmp_path)
    skilled = replace(sample_profile, id="skilled", allowed_tools=[], allowed_skills=["zorble-guide"])
    plain = replace(sample_profile, id="plain", allowed_tools=[], allowed_skills=[])
    registry = AgentRegistry(repo_for(skilled, plain), tmp_path)
    await registry.start()
    try:
        calls = 0
        skilled_tools = []
        plain_tools = []

        async def model(messages, info):
            nonlocal calls
            calls += 1
            skilled_tools.append({tool.name for tool in info.function_tools})
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart("load_capability", {"id": "zorble-guide"}, tool_call_id="s1")]
                )
            assert "ZORBLE-742" in str(messages)
            return ModelResponse(parts=[TextPart("ZORBLE-742")])

        deps = RunDeps(
            tools=run_deps.tools,
            profile=skilled,
            speaker_label="Known",
            session_id="skill-session",
        )
        result = await registry.get_agent("skilled").run(
            "use the zorble guide", deps=deps, model=FunctionModel(model)
        )

        assert result.output == "ZORBLE-742"
        assert "load_capability" in skilled_tools[0]

        async def capture_plain(messages, info):
            plain_tools.append({tool.name for tool in info.function_tools})
            return ModelResponse(parts=[TextPart("plain")])

        deps.profile = plain
        await registry.get_agent("plain").run("hello", deps=deps, model=FunctionModel(capture_plain))
        assert plain_tools == [set()]
    finally:
        await registry.close()


async def test_empty_skill_selection_adds_no_loader_even_when_catalog_has_skills(
    tmp_path, sample_profile, run_deps
):
    write_skill(tmp_path)
    sample_profile.allowed_tools = []
    sample_profile.allowed_skills = []
    registry = AgentRegistry(repo_for(sample_profile), tmp_path)
    await registry.start()
    try:
        async def capture(messages, info):
            assert info.function_tools == []
            return ModelResponse(parts=[TextPart("ok")])

        run_deps.profile = sample_profile
        await registry.get_agent("general").run("hello", deps=run_deps, model=FunctionModel(capture))
    finally:
        await registry.close()


async def test_unknown_skill_fails_startup_with_profile_and_skill(tmp_path, sample_profile):
    sample_profile.allowed_skills = ["missing-skill"]
    registry = AgentRegistry(repo_for(sample_profile), tmp_path)

    with pytest.raises(ValueError, match="general.*missing-skill"):
        await registry.start()
