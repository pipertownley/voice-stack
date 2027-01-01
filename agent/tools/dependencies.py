"""Dependencies available to built-in tools for one turn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import AgentProfile

    from .get_weather import WeatherService
    from .manage_notes import NotesService
    from .memory import MemoryToolService
    from .set_speaker_name import PipelineService
    from .web import WebService


class ToolService:
    """The services the tools call, bundled so a turn carries one object."""

    def __init__(
        self,
        memory_service: MemoryToolService,
        pipeline_service: PipelineService,
        web_service: WebService,
        notes_service: NotesService,
        weather_service: WeatherService,
    ) -> None:
        self.memory = memory_service
        self.pipeline = pipeline_service
        self.web = web_service
        self.notes = notes_service
        self.weather = weather_service


@dataclass
class RunDeps:
    """Everything a tool needs that varies per turn."""

    tools: ToolService
    profile: AgentProfile
    speaker_id: str | None = None
    speaker_label: str | None = None
    session_id: str = ""
    trusted: bool = True
