"""Dependencies available to built-in tools for one turn."""

from dataclasses import dataclass

from config import AgentProfile
from memory import MemoryService
from notes import NotesService
from pipeline import PipelineService
from web_tools import WebService


class ToolService:
    """The services the tools call, bundled so a turn carries one object."""

    def __init__(
        self,
        memory_service: MemoryService,
        pipeline_service: PipelineService,
        web_service: WebService,
        notes_service: NotesService,
    ) -> None:
        self.memory = memory_service
        self.pipeline = pipeline_service
        self.web = web_service
        self.notes = notes_service


@dataclass
class RunDeps:
    """Everything a tool needs that varies per turn."""

    tools: ToolService
    profile: AgentProfile
    speaker_id: str | None = None
    speaker_label: str | None = None
    session_id: str = ""
    trusted: bool = True
