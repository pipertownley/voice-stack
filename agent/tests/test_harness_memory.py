from dataclasses import replace

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import SqliteMemoryStore
from test_registry import repo_for

from config import HarnessMemoryConfig
from llm.registry import AgentRegistry
from tools import RunDeps


def memory_profile(sample_profile, tmp_path, profile_id="memory"):
    return replace(
        sample_profile,
        id=profile_id,
        allowed_tools=[],
        memory=HarnessMemoryConfig(backend="sqlite", database=str(tmp_path / "harness.db")),
    )


def memory_deps(profile, tool_service, speaker_id="SPK-A", session_id="session-A", trusted=True):
    return RunDeps(
        tools=tool_service,
        profile=profile,
        speaker_id=speaker_id,
        speaker_label="Known" if speaker_id else None,
        session_id=session_id,
        trusted=trusted,
    )


async def run_write(agent, deps, content):
    calls = 0

    async def model(messages, info):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[ToolCallPart("write_memory", {"content": content}, tool_call_id="m1")]
            )
        return ModelResponse(parts=[TextPart("saved")])

    await agent.run("save this", deps=deps, model=FunctionModel(model))


async def test_real_sqlite_model_write_read_search_metadata_and_persistence(
    tmp_path, sample_profile, tool_service, mock_http_client
):
    profile = memory_profile(sample_profile, tmp_path)
    registry = AgentRegistry(repo_for(profile), tmp_path)
    await registry.start()
    deps = memory_deps(profile, tool_service, trusted=False)
    calls = 0
    offered = []

    async def model(messages, info):
        nonlocal calls
        calls += 1
        offered.append({tool.name for tool in info.function_tools})
        scripted = [
            ToolCallPart("write_memory", {"content": "quorvex-7319"}, tool_call_id="m1"),
            ToolCallPart("read_memory", {"file": "MEMORY.md"}, tool_call_id="m2"),
            ToolCallPart("search_memory", {"query": "quorvex"}, tool_call_id="m3"),
        ]
        if calls <= 3:
            return ModelResponse(parts=[scripted[calls - 1]])
        return ModelResponse(parts=[TextPart("done")])

    result = await registry.get_agent("memory").run("remember", deps=deps, model=FunctionModel(model))
    store = next(iter(registry.memory_stores.values()))
    file = await store.read("speaker/SPK-A/memory/MEMORY.md", max_chars=65536)

    assert result.output == "done"
    assert offered[0] == {"write_memory", "read_memory", "delete_memory", "search_memory"}
    assert file.content == "quorvex-7319\n"
    assert file.metadata == {
        "profile_id": "memory",
        "session_id": "session-A",
        "speaker_id": "SPK-A",
        "trusted": "false",
    }
    tool_results = [
        part.content for message in result.new_messages() for part in message.parts if part.part_kind == "tool-return"
    ]
    assert tool_results[1] == "quorvex-7319\n"
    assert "quorvex-7319" in str(tool_results[2])
    assert "metadata" not in str(result.all_messages())
    mock_http_client.get.assert_not_awaited()
    mock_http_client.post.assert_not_awaited()

    recreated = SqliteMemoryStore(database=tmp_path / "harness.db")
    persisted = await recreated.read("speaker/SPK-A/memory/MEMORY.md", max_chars=65536)
    assert persisted.content == file.content
    await registry.close()


async def test_speaker_isolation_and_session_fallback(tmp_path, sample_profile, tool_service):
    profile = memory_profile(sample_profile, tmp_path)
    registry = AgentRegistry(repo_for(profile), tmp_path)
    await registry.start()
    agent = registry.get_agent("memory")

    await run_write(agent, memory_deps(profile, tool_service, speaker_id="SPK-A"), "alpha-zorble")
    await run_write(agent, memory_deps(profile, tool_service, speaker_id="SPK-B"), "beta-zorble")
    await run_write(
        agent,
        memory_deps(profile, tool_service, speaker_id=None, session_id="session-C"),
        "session-zorble",
    )

    store = next(iter(registry.memory_stores.values()))
    speaker_a = await store.read("speaker/SPK-A/memory/MEMORY.md", max_chars=65536)
    speaker_b = await store.read("speaker/SPK-B/memory/MEMORY.md", max_chars=65536)
    session = await store.read("session/session-C/memory/MEMORY.md", max_chars=65536)
    assert speaker_a.content == "alpha-zorble\n"
    assert speaker_b.content == "beta-zorble\n"
    assert session.content == "session-zorble\n"
    await registry.close()


async def test_no_snapshot_is_injected_and_metadata_is_not_in_tool_schema(
    tmp_path, sample_profile, tool_service
):
    profile = memory_profile(sample_profile, tmp_path)
    registry = AgentRegistry(repo_for(profile), tmp_path)
    await registry.start()
    store = next(iter(registry.memory_stores.values()))
    await store.write_with_metadata(
        "speaker/SPK-A/memory/MEMORY.md",
        "never-inject-quorvex-992",
        expected_version=None,
        metadata={"profile_id": "memory"},
    )

    async def model(messages, info):
        rendered = str(messages) + (info.instructions or "")
        assert "never-inject-quorvex-992" not in rendered
        write_tool = next(tool for tool in info.function_tools if tool.name == "write_memory")
        assert set(write_tool.parameters_json_schema["properties"]) == {"content", "file", "old_text"}
        return ModelResponse(parts=[TextPart("ok")])

    await registry.get_agent("memory").run(
        "hello", deps=memory_deps(profile, tool_service), model=FunctionModel(model)
    )
    await registry.close()


async def test_profiles_sharing_a_database_share_one_store(tmp_path, sample_profile):
    first = memory_profile(sample_profile, tmp_path, "first")
    second = memory_profile(sample_profile, tmp_path, "second")
    registry = AgentRegistry(repo_for(first, second), tmp_path)
    await registry.start()

    assert len(registry.memory_stores) == 1
    first_memory = next(
        capability
        for capability in registry.get_agent("first")._root_capability.capabilities
        if isinstance(capability, Memory)
    )
    second_memory = next(
        capability
        for capability in registry.get_agent("second")._root_capability.capabilities
        if isinstance(capability, Memory)
    )
    assert first_memory.store is second_memory.store
    await registry.close()


@pytest.mark.parametrize("changed_id", ["speaker_id", "session_id", "profile_id"])
async def test_similar_ids_have_distinct_notebooks(tmp_path, sample_profile, tool_service, changed_id):
    profile = memory_profile(sample_profile, tmp_path, "alpha")
    other_profile = replace(profile, id="ａｌｐｈａ") if changed_id == "profile_id" else profile
    registry = AgentRegistry(repo_for(profile, other_profile), tmp_path)
    await registry.start()
    try:
        speaker_id = None if changed_id == "session_id" else "alpha"
        first = memory_deps(profile, tool_service, speaker_id=speaker_id, session_id="alpha")
        second = memory_deps(
            other_profile,
            tool_service,
            speaker_id="ａｌｐｈａ" if changed_id == "speaker_id" else speaker_id,
            session_id=" alpha " if changed_id == "session_id" else "alpha",
        )
        await run_write(registry.get_agent(first.profile.id), first, "first-zorble")
        await run_write(registry.get_agent(second.profile.id), second, "second-quorvex")

        async def read_note(messages, info):
            part = messages[-1].parts[0]
            if part.part_kind == "tool-return":
                return ModelResponse(parts=[TextPart(part.content)])
            return ModelResponse(parts=[ToolCallPart("read_memory", {"file": "MEMORY.md"}, tool_call_id="read")])

        for deps, expected in ((first, "first-zorble\n"), (second, "second-quorvex\n")):
            result = await registry.get_agent(deps.profile.id).run(
                "read my notebook", deps=deps, model=FunctionModel(read_note)
            )
            assert result.output == expected
    finally:
        await registry.close()
