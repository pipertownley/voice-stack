import json
import logging
import os
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import AsyncExitStack
from pathlib import Path

from pydantic_ai import RunContext
from pydantic_ai.mcp import load_mcp_toolsets
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import Memory, Skills
from pydantic_ai_harness.memory import SqliteMemoryStore

from config import AgentProfile, ProfileRepository
from tools import TOOL_NAMES, RunDeps

from .agent import create_agent

logger = logging.getLogger(__name__)

SERVER_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
MCP_ENV_REFERENCE_RE = re.compile(r"\$\{([^}:]+)(?:(:-)[^}]*)?\}")
MEMORY_SEGMENT_LIMIT = 200
MEMORY_SEGMENT_RE = re.compile(r"[A-Za-z0-9_.-]+")
MEMORY_TOOL_NAMES = {"write_memory", "read_memory", "delete_memory", "search_memory"}


def _memory_id_path(value: str) -> str:
    if (
        len(value) <= MEMORY_SEGMENT_LIMIT
        and MEMORY_SEGMENT_RE.fullmatch(value)
        and value != "."
        and ".." not in value
    ):
        return value

    # Keep existing single-segment IDs. The markers frame a separate, reversible
    # representation, and neither marker can occur in a hex segment.
    encoded = value.encode("utf-8", errors="surrogatepass").hex()
    segments = [
        encoded[offset : offset + MEMORY_SEGMENT_LIMIT]
        for offset in range(0, len(encoded), MEMORY_SEGMENT_LIMIT)
    ]
    return "/".join(["encoded", *segments, "end"])


def memory_namespace(ctx: RunContext[RunDeps]) -> str:
    if ctx.deps.speaker_id:
        return f"speaker/{_memory_id_path(ctx.deps.speaker_id)}"
    return f"session/{_memory_id_path(ctx.deps.session_id)}"


def memory_write_metadata(ctx: RunContext[RunDeps]) -> dict[str, str]:
    metadata = {
        "profile_id": ctx.deps.profile.id,
        "session_id": ctx.deps.session_id,
        "trusted": str(ctx.deps.trusted).lower(),
    }
    if ctx.deps.speaker_id:
        metadata["speaker_id"] = ctx.deps.speaker_id
    return metadata


def _mcp_config_strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _mcp_config_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _mcp_config_strings(item)


def _validate_server_entry(key: str, entry) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"MCP server {key} configuration must be a mapping")

    def string_list(field: str) -> None:
        value = entry.get(field)
        if value is not None and (
            not isinstance(value, list) or any(not isinstance(item, str) for item in value)
        ):
            raise ValueError(f"MCP server {key} field {field} must be a list of strings")

    def string_map(field: str) -> None:
        value = entry.get(field)
        if value is not None and (
            not isinstance(value, dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items())
        ):
            raise ValueError(f"MCP server {key} field {field} must be a string mapping")

    if "command" in entry:
        if not isinstance(entry["command"], str):
            raise ValueError(f"MCP server {key} field command must be a string")
        string_list("args")
        string_map("env")
        if entry.get("cwd") is not None and not isinstance(entry["cwd"], str):
            raise ValueError(f"MCP server {key} field cwd must be a string")
    elif "url" in entry:
        if not isinstance(entry["url"], str):
            raise ValueError(f"MCP server {key} field url must be a string")
        string_map("headers")
    else:
        raise ValueError(f"MCP server {key} must configure command or url")

    # Diagnose missing variables before the loader expands values from every server.
    for value in _mcp_config_strings(entry):
        for name, has_default in MCP_ENV_REFERENCE_RE.findall(value):
            if not has_default and name not in os.environ:
                raise ValueError(f"MCP server {key} requires environment variable {name!r}")


class AgentRegistry:
    def __init__(
        self,
        profile_repo: ProfileRepository,
        config_path: str | Path,
        mcp_toolsets: Mapping[str, AbstractToolset] | None = None,
    ) -> None:
        self.profile_repo = profile_repo
        self.config_path = Path(config_path).resolve()
        self._provided_mcp_toolsets = dict(mcp_toolsets) if mcp_toolsets is not None else None
        self.agents = {}
        self.mcp_toolsets: dict[str, AbstractToolset] = {}
        self.memory_stores: dict[Path, SqliteMemoryStore] = {}
        self.mcp_discovery_ms: dict[str, tuple[float, float]] = {}
        self._mcp_tool_names: dict[str, set[str]] = {}
        self._exit_stack = AsyncExitStack()
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        try:
            available_toolsets = self._load_mcp_toolsets()
            capabilities = await self._build_capabilities()
            selected_servers = sorted(
                {name for profile in self.profile_repo.profiles.values() for name in profile.allowed_mcps}
            )
            for server_key in selected_servers:
                toolset = available_toolsets[server_key]
                try:
                    await self._exit_stack.enter_async_context(toolset)
                except Exception as error:
                    raise RuntimeError(
                        f"MCP startup failed for server {server_key}: {type(error).__name__}"
                    ) from None
                self.mcp_toolsets[server_key] = toolset
                cold_names, cold_ms = await self._discover(server_key, toolset)
                _, warm_ms = await self._discover(server_key, toolset)
                self._mcp_tool_names[server_key] = cold_names
                self.mcp_discovery_ms[server_key] = (cold_ms, warm_ms)
                logger.info(
                    "MCP discovery for %s: cold %.1fms, warm %.1fms",
                    server_key,
                    cold_ms,
                    warm_ms,
                )

            for profile in self.profile_repo.profiles.values():
                server_keys = sorted(set(profile.allowed_mcps))
                self._validate_tool_names(profile, server_keys)
                self.agents[profile.id] = create_agent(
                    capabilities=capabilities[profile.id],
                    toolsets=[self.mcp_toolsets[name] for name in server_keys],
                    name=f"voice_agent_{profile.id}",
                )
            self._started = True
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        await self._exit_stack.aclose()
        self._exit_stack = AsyncExitStack()
        self.agents.clear()
        self.mcp_toolsets.clear()
        self._mcp_tool_names.clear()
        self._started = False

    def get_agent(self, profile_id: str):
        try:
            return self.agents[profile_id]
        except KeyError:
            raise KeyError(f"agent not registered for profile {profile_id}") from None

    async def _build_capabilities(self) -> dict[str, list]:
        workspace = LocalWorkspaceBackend(self.config_path)
        capabilities: dict[str, list] = {}
        for profile in self.profile_repo.profiles.values():
            profile_capabilities = []
            if profile.allowed_skills:
                skills = Skills(
                    "_skills",
                    include=profile.allowed_skills,
                    unknown_names="error",
                    workspace=workspace,
                    read_files=False,
                )
                try:
                    catalog = await skills.load()
                except Exception as error:
                    raise ValueError(
                        f"skill validation failed for profile {profile.id}: {error}"
                    ) from None
                loaded = {skill.name for skill in catalog.skills if skill.model_invocable}
                missing = set(profile.allowed_skills) - loaded
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(f"profile {profile.id} selected invalid skills: {names}")
                profile_capabilities.append(skills)
            if profile.memory is not None:
                agent_name = _memory_id_path(profile.id)
                database = Path(profile.memory.database).expanduser().resolve()
                database.parent.mkdir(parents=True, exist_ok=True)
                store = self.memory_stores.get(database)
                if store is None:
                    store = SqliteMemoryStore(database=database)
                    self.memory_stores[database] = store
                profile_capabilities.append(
                    Memory(
                        store,
                        agent_name=agent_name,
                        namespace=memory_namespace,
                        inject_memory=False,
                        write_metadata=memory_write_metadata,
                    )
                )
            capabilities[profile.id] = profile_capabilities
        return capabilities

    def _load_mcp_toolsets(self) -> dict[str, AbstractToolset]:
        if self._provided_mcp_toolsets is not None:
            available = self._provided_mcp_toolsets
            server_keys = set(available)
        else:
            path = self.config_path / "mcp.json"
            if not path.is_file():
                server_keys = set()
                available = {}
            else:
                try:
                    root = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    raise ValueError(f"malformed MCP configuration: {path}") from None
                if not isinstance(root, dict) or not isinstance(root.get("mcpServers"), dict):
                    raise ValueError(f"MCP configuration {path} must contain an mcpServers mapping")
                servers = root["mcpServers"]
                for key, entry in servers.items():
                    if not isinstance(key, str) or not SERVER_KEY_RE.fullmatch(key):
                        raise ValueError(f"invalid MCP server key: {key}")
                    _validate_server_entry(key, entry)
                self._validate_selected_servers(set(servers))
                try:
                    loaded = load_mcp_toolsets(path)
                except Exception as error:
                    raise ValueError(
                        f"could not load MCP configuration {path}: {type(error).__name__}"
                    ) from None
                available = {}
                for toolset in loaded:
                    key = getattr(toolset, "prefix", None)
                    if key not in servers:
                        raise ValueError(f"MCP loader returned an unknown server prefix: {key}")
                    available[key] = toolset
                server_keys = set(servers)
        for key in server_keys:
            if not SERVER_KEY_RE.fullmatch(key):
                raise ValueError(f"invalid MCP server key: {key}")
        self._validate_selected_servers(server_keys)
        return available

    def _validate_selected_servers(self, server_keys: set[str]) -> None:
        for profile in self.profile_repo.profiles.values():
            for server_key in profile.allowed_mcps:
                if server_key not in server_keys:
                    raise ValueError(
                        f"profile {profile.id} selects unknown MCP server {server_key}"
                    )

    async def _discover(self, server_key: str, toolset: AbstractToolset):
        ctx = RunContext(deps=None, model=None, usage=RunUsage())
        start = time.perf_counter()
        try:
            tools = await toolset.get_tools(ctx)
        except Exception as error:
            raise RuntimeError(
                f"MCP discovery failed for server {server_key}: {type(error).__name__}"
            ) from None
        elapsed_ms = (time.perf_counter() - start) * 1000
        return set(tools), elapsed_ms

    def _validate_tool_names(self, profile: AgentProfile, server_keys: list[str]) -> None:
        owners = {name: "built-in tools" for name in TOOL_NAMES}
        if profile.allowed_skills:
            owners["load_capability"] = "skills"
        if profile.memory is not None:
            for name in MEMORY_TOOL_NAMES:
                if name in owners:
                    raise ValueError(f"tool name collision for profile {profile.id}: {name}")
                owners[name] = "Harness memory"
        for server_key in server_keys:
            for name in sorted(self._mcp_tool_names[server_key]):
                if name in owners:
                    raise ValueError(
                        f"tool prefix collision for profile {profile.id}, "
                        f"MCP server {server_key}: {name} already owned by {owners[name]}"
                    )
                owners[name] = f"MCP server {server_key}"
