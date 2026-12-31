import asyncio
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastmcp import FastMCP
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from test_registry import repo_for

from llm import stream_turn
from llm.registry import AgentRegistry
from tools import RunDeps

FIXTURES = Path(__file__).parent / "fixtures"


def make_server():
    server = FastMCP("registry-probe")

    @server.tool
    def get_time() -> str:
        return "12:34 ZORBLE"

    return server


def profiles(sample_profile):
    enabled = replace(
        sample_profile,
        id="enabled",
        allowed_tools=[],
        allowed_mcps=["example_server"],
    )
    isolated = replace(sample_profile, id="isolated", allowed_tools=[], allowed_mcps=[])
    return enabled, isolated


@pytest.mark.parametrize("server_keys", [["example_server"], ["example_server", "example_server"]])
async def test_real_mcp_discovery_prefix_invocation_and_profile_isolation(
    tmp_path, sample_profile, run_deps, server_keys
):
    enabled, isolated = profiles(sample_profile)
    enabled = replace(enabled, allowed_mcps=server_keys)
    toolset = MCPToolset(make_server()).prefixed("example_server")
    registry = AgentRegistry(
        repo_for(enabled, isolated), tmp_path, mcp_toolsets={"example_server": toolset}
    )
    await registry.start()
    try:
        calls = 0

        async def model(messages, info):
            nonlocal calls
            calls += 1
            assert {tool.name for tool in info.function_tools} == {"example_server_get_time"}
            if calls == 1:
                return ModelResponse(
                    parts=[ToolCallPart("example_server_get_time", {}, tool_call_id="m1")]
                )
            assert messages[-1].parts[0].content == "12:34 ZORBLE"
            return ModelResponse(parts=[TextPart("The time is 12:34 ZORBLE")])

        deps = RunDeps(tools=run_deps.tools, profile=enabled, speaker_label="Known")
        result = await registry.get_agent("enabled").run(
            "what time is it?", deps=deps, model=FunctionModel(model)
        )
        assert result.output == "The time is 12:34 ZORBLE"
        assert registry.mcp_discovery_ms["example_server"][0] > 0

        async def isolated_model(messages, info):
            assert info.function_tools == []
            return ModelResponse(parts=[TextPart("isolated")])

        deps.profile = isolated
        await registry.get_agent("isolated").run("hello", deps=deps, model=FunctionModel(isolated_model))
    finally:
        await registry.close()


async def test_real_mcp_invocation_streams_tool_call_and_final(tmp_path, sample_profile, run_deps):
    enabled, _ = profiles(sample_profile)
    toolset = MCPToolset(make_server()).prefixed("example_server")
    registry = AgentRegistry(repo_for(enabled), tmp_path, mcp_toolsets={"example_server": toolset})
    await registry.start()
    try:
        calls = 0

        async def model(messages, info):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield {
                    0: DeltaToolCall(
                        name="example_server_get_time", json_args="{}", tool_call_id="m1"
                    )
                }
            else:
                yield "The time is 12:34 ZORBLE"

        deps = RunDeps(tools=run_deps.tools, profile=enabled, speaker_label="Known")
        events = [
            event
            async for event in stream_turn(
                registry.get_agent("enabled"),
                "what time is it?",
                deps,
                [],
                FunctionModel(stream_function=model),
                {},
            )
        ]

        tool_event = next(event for event in events if event["type"] == "tool_call")
        assert tool_event["name"] == "example_server_get_time"
        assert tool_event["result"] == "12:34 ZORBLE"
        assert events[-1]["type"] == "final"
        assert events[-1]["text"] == "The time is 12:34 ZORBLE"
    finally:
        await registry.close()


def write_stdio_config(tmp_path, key="stdio_server", pid_file=None):
    env = {"MCP_PROBE_VALUE": "${MCP_PROBE_VALUE:-stdio-zorble-419}"}
    if pid_file is not None:
        env["MCP_PID_FILE"] = str(pid_file)
    config = {
        "mcpServers": {
            key: {
                "command": sys.executable,
                "args": [str(FIXTURES / "stdio_mcp_server.py")],
                "env": env,
                "cwd": str(FIXTURES),
            }
        }
    }
    (tmp_path / "mcp.json").write_text(json.dumps(config), encoding="utf-8")


async def assert_process_stopped(pid):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"MCP subprocess {pid} is still running")


async def test_real_stdio_config_invocation_and_shutdown(
    tmp_path, sample_profile, run_deps, monkeypatch
):
    monkeypatch.setenv("MCP_PROBE_VALUE", "expanded-zorble-820")
    write_stdio_config(tmp_path)
    profile = replace(sample_profile, allowed_tools=[], allowed_mcps=["stdio_server"])
    registry = AgentRegistry(repo_for(profile), tmp_path)
    await registry.start()
    calls = 0

    async def model(messages, info):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[ToolCallPart("stdio_server_probe_identity", {}, tool_call_id="m1")]
            )
        return ModelResponse(parts=[TextPart("done")])

    deps = RunDeps(tools=run_deps.tools, profile=profile, speaker_label="Known")
    result = await registry.get_agent("general").run("probe", deps=deps, model=FunctionModel(model))
    tool_return = next(
        part for message in result.new_messages() for part in message.parts if part.part_kind == "tool-return"
    )
    value, raw_pid = tool_return.content.rsplit(":", 1)
    assert value == "expanded-zorble-820"
    await registry.close()
    await assert_process_stopped(int(raw_pid))


async def test_startup_collision_closes_already_started_stdio_server(
    tmp_path, sample_profile
):
    pid_file = tmp_path / "server.pid"
    write_stdio_config(tmp_path, key="get", pid_file=pid_file)
    profile = replace(sample_profile, allowed_mcps=["get"])
    registry = AgentRegistry(repo_for(profile), tmp_path)

    with pytest.raises(ValueError, match="general.*get.*get_current_time"):
        await registry.start()

    await assert_process_stopped(int(pid_file.read_text(encoding="utf-8")))


async def test_missing_environment_variable_names_server_without_showing_credentials(
    tmp_path, sample_profile, monkeypatch
):
    monkeypatch.delenv("MCP_REQUIRED_TOKEN", raising=False)
    monkeypatch.setenv("MCP_PRESENT_TOKEN", "quorvex-private-credential")
    config = {
        "mcpServers": {
            "first_server": {"url": "https://example.com/${MCP_PATH:-mcp}"},
            "second_server": {
                "url": "https://example.com/mcp",
                "headers": {"Authorization": "Bearer ${MCP_PRESENT_TOKEN} ${MCP_REQUIRED_TOKEN}"},
            },
        }
    }
    (tmp_path / "mcp.json").write_text(json.dumps(config), encoding="utf-8")
    profile = replace(sample_profile, allowed_mcps=["second_server"])
    registry = AgentRegistry(repo_for(profile), tmp_path)

    with pytest.raises(ValueError, match="second_server.*MCP_REQUIRED_TOKEN") as failure:
        await registry.start()

    assert "quorvex-private-credential" not in str(failure.value)
