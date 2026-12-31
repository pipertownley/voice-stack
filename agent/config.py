import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from log_config import configure_logging

configure_logging("agent")
logger = logging.getLogger(__name__)

LLM_URL = os.environ.get("LLM_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "none")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2")
MEMORY_URL = os.environ.get("MEMORY_URL", "http://memory:3000")
SESSION_TIMEOUT = int(os.environ.get("AGENT_SESSION_TIMEOUT_SECS", "60"))
PIPELINE_URL = os.environ.get("PIPELINE_URL", "http://audio-pipeline:3002")
AGENTS_CONFIG_PATH = os.environ.get("AGENTS_CONFIG_PATH", "agents")
NOTES_DIR = Path(os.environ.get("NOTES_DIR", "notes"))

# The agent's local timezone. Drives the date line at the top of the system
# prompt and the get_current_time tool. Fort Collins runs on Mountain Time,
# whose tzdata identifier is America/Denver (all of Colorado shares it).
AGENT_TIMEZONE = os.environ.get("AGENT_TIMEZONE") or "America/Denver"
AGENT_TZ = ZoneInfo(AGENT_TIMEZONE)

DEFAULT_VOICE: str | None = os.environ.get("VOICE")
_default_temperature_raw: str | None = os.environ.get("TEMPERATURE")
DEFAULT_TEMPERATURE: float | None = None
if _default_temperature_raw is not None:
    try:
        DEFAULT_TEMPERATURE = float(_default_temperature_raw)
    except ValueError:
        DEFAULT_TEMPERATURE = None
_default_max_tokens_raw: str | None = os.environ.get("MAX_TOKENS")
DEFAULT_MAX_TOKENS: int | None = None
if _default_max_tokens_raw is not None:
    try:
        DEFAULT_MAX_TOKENS = int(_default_max_tokens_raw)
    except ValueError:
        DEFAULT_MAX_TOKENS = None

# Aliases used by the API layer.
DEFAULT_MODEL = LLM_MODEL

# Bottom of the thinking/reasoning-effort precedence chain: an individual profile's own
# agent.yaml wins, then the deployment-wide default in agents.yaml, then these. Unset by
# any deployment today; kept as an ops-level escape hatch that doesn't require a code change.
DEFAULT_THINKING_ENABLED = os.environ.get("DEFAULT_THINKING_ENABLED", "false").lower() == "true"
DEFAULT_REASONING_EFFORT = os.environ.get("DEFAULT_REASONING_EFFORT") or None


@dataclass(frozen=True)
class HarnessMemoryConfig:
    backend: str
    database: str


@dataclass
class AgentProfile:
    id: str
    name: str
    description: str
    prompt: str
    is_default: bool = False
    voice: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    thinking: bool | None = None
    reasoning_effort: str | None = None
    stream: bool = True
    allowed_tools: list[str] | None = None
    allowed_skills: list[str] = field(default_factory=list)
    allowed_mcps: list[str] = field(default_factory=list)
    memory: HarnessMemoryConfig | None = None

    @classmethod
    def from_dict(
        cls,
        id: str,
        prompt: str,
        data: dict,
        default_voice: str | None,
        default_model: str,
        default_temperature: float | None,
        default_max_tokens: int | None,
        default_thinking: bool,
        default_reasoning_effort: str | None,
        default_stream: bool = True,
    ) -> "AgentProfile":
        allowed_tools = data.get("allowed_tools")
        if allowed_tools is not None and not isinstance(allowed_tools, list):
            raise ValueError(f"allowed_tools must be a list for profile {id}")
        allowed_skills = data.get("allowed_skills") or []
        if not isinstance(allowed_skills, list):
            raise ValueError(f"allowed_skills must be a list for profile {id}")
        allowed_mcps = data.get("allowed_mcps") or []
        if not isinstance(allowed_mcps, list):
            raise ValueError(f"allowed_mcps must be a list for profile {id}")
        memory = None
        memory_data = data.get("memory")
        if memory_data is not None:
            if not isinstance(memory_data, dict):
                raise ValueError(f"memory must be a mapping for profile {id}")
            unknown_keys = set(memory_data) - {"backend", "database"}
            if unknown_keys:
                names = ", ".join(sorted(str(key) for key in unknown_keys))
                raise ValueError(f"unsupported memory config keys for profile {id}: {names}")
            backend = memory_data.get("backend")
            if backend != "sqlite":
                raise ValueError(f"unsupported memory backend for profile {id}: {backend}")
            database = memory_data.get("database")
            if not isinstance(database, str) or not database.strip():
                raise ValueError(f"memory.database must be a non-empty path for profile {id}")
            memory = HarnessMemoryConfig(backend=backend, database=database)

        temperature = data.get("temperature")
        if temperature is not None:
            temperature = float(temperature)
        max_tokens = data.get("max_tokens")
        if max_tokens is not None:
            max_tokens = int(max_tokens)
        thinking = data.get("thinking")
        if thinking is not None:
            thinking = bool(thinking)
        if thinking is True and not data.get("reasoning_effort"):
            raise ValueError(f"agent.yaml for {id} sets thinking: true but no reasoning_effort")
        stream = data.get("stream")
        if stream is not None:
            stream = bool(stream)

        return cls(
            id=id,
            name=str(data["name"]),
            description=str(data["description"]),
            prompt=prompt,
            is_default=False,
            voice=data.get("voice") if data.get("voice") is not None else default_voice,
            model=data.get("model") if data.get("model") is not None else default_model,
            temperature=temperature if temperature is not None else default_temperature,
            max_tokens=max_tokens if max_tokens is not None else default_max_tokens,
            thinking=thinking if thinking is not None else default_thinking,
            reasoning_effort=data.get("reasoning_effort") or default_reasoning_effort,
            stream=stream if stream is not None else default_stream,
            allowed_tools=allowed_tools,
            allowed_skills=allowed_skills,
            allowed_mcps=allowed_mcps,
            memory=memory,
        )


def _load_prompt_file(
    path: Path,
    shared_dir: Path | None = None,
    visited: set[Path] | None = None,
) -> str:
    if visited is None:
        visited = set()
    abs_path = path.resolve()
    if abs_path in visited:
        raise ValueError(f"prompt include cycle detected: {abs_path}")
    if not path.is_file():
        raise FileNotFoundError(f"prompt file not found: {path}")

    visited = visited | {abs_path}
    lines_out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("@") and stripped.endswith(".md"):
            include_name = stripped[1:]
            if "/" in include_name or "\\" in include_name or include_name.startswith("."):
                lines_out.append(line)
                continue
            include_path = path.parent / include_name
            if not include_path.is_file() and shared_dir is not None:
                include_path = shared_dir / include_name
            if not include_path.is_file():
                raise FileNotFoundError(f"prompt include not found: {stripped}")
            lines_out.append(_load_prompt_file(include_path, shared_dir, visited))
        else:
            lines_out.append(line)
    return "\n".join(lines_out)


class ProfileRepository:
    def __init__(
        self,
        config_path: str,
        default_voice: str | None = DEFAULT_VOICE,
        default_temperature: float | None = DEFAULT_TEMPERATURE,
        default_max_tokens: int | None = DEFAULT_MAX_TOKENS,
        default_model: str = LLM_MODEL,
    ):
        self.config_path = config_path
        self.default_voice = default_voice
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.default_model = default_model
        self.profiles: dict[str, AgentProfile] = {}
        self.default_profile_id: str = ""

    def load(self) -> None:
        self.profiles, self.default_profile_id = self._load()

    def _load(self) -> tuple[dict[str, AgentProfile], str]:
        config_dir = Path(self.config_path)
        if not config_dir.is_dir():
            raise FileNotFoundError(f"agents config directory not found: {self.config_path}")

        agents_yaml = config_dir / "agents.yaml"
        if not agents_yaml.is_file():
            raise FileNotFoundError(f"agents.yaml not found in {self.config_path}")
        root = yaml.safe_load(agents_yaml.read_text(encoding="utf-8")) or {}
        if not isinstance(root, dict):
            raise ValueError("agents.yaml must be a YAML mapping")
        default_profile = root.get("default_profile")
        default_stream = bool(root.get("stream", True))
        global_thinking_raw = root.get("thinking")
        global_thinking = bool(global_thinking_raw) if global_thinking_raw is not None else DEFAULT_THINKING_ENABLED
        global_reasoning_effort = root.get("reasoning_effort") or DEFAULT_REASONING_EFFORT
        if global_thinking and not global_reasoning_effort:
            raise ValueError("agents.yaml sets thinking: true but no reasoning_effort")

        shared_dir = config_dir / "_shared"

        profiles: dict[str, AgentProfile] = {}
        for entry in config_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            profile_id = entry.name
            agent_yaml = entry / "agent.yaml"
            prompt_file = entry / "AGENT.md"
            if not agent_yaml.is_file():
                continue
            if not prompt_file.is_file():
                raise FileNotFoundError(f"prompt file missing for profile {profile_id}: {prompt_file}")

            data = yaml.safe_load(agent_yaml.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"agent.yaml for {profile_id} must be a YAML mapping")
            for required in ("name", "description"):
                if required not in data:
                    raise ValueError(f"agent.yaml for {profile_id} missing required field '{required}'")

            prompt = _load_prompt_file(prompt_file, shared_dir)
            profile = AgentProfile.from_dict(
                profile_id,
                prompt,
                data,
                self.default_voice,
                self.default_model,
                self.default_temperature,
                self.default_max_tokens,
                global_thinking,
                global_reasoning_effort,
                default_stream,
            )
            if profile.id in profiles:
                raise ValueError(f"duplicate profile id: {profile.id}")
            profiles[profile.id] = profile

        if not profiles:
            raise ValueError("no agent profiles found")

        if default_profile is None:
            default_id = next(iter(profiles))
            logger.warning("default_profile not set in agents.yaml; using %s", default_id)
        elif default_profile not in profiles:
            raise ValueError(f"default_profile '{default_profile}' not found")
        else:
            default_id = default_profile

        for p in profiles.values():
            p.is_default = p.id == default_id

        return profiles, default_id

    def get_profile(self, profile_id: str | None = None) -> AgentProfile:
        if profile_id and profile_id in self.profiles:
            return self.profiles[profile_id]
        return self.profiles[self.default_profile_id]
