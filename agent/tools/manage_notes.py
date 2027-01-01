"""Markdown-backed shared notes and todo storage."""

from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic_ai import RunContext, Tool

from .dependencies import RunDeps


class NotesService:
    """Perform constrained CRUD operations inside one notes directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    async def manage(self, args: dict) -> str:
        action = str(args.get("action", "")).lower()
        if action == "list":
            return self._list(str(args.get("path", "")))
        if action == "read":
            path = self._note_path(str(args.get("path", "")))
            return path.read_text(encoding="utf-8") if path.is_file() else "note not found"
        if action in {"create", "update"}:
            path = self._note_path(str(args.get("path", "")))
            exists = path.exists()
            if action == "create" and exists:
                return "note already exists"
            if action == "update" and not exists:
                return "note not found"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(args.get("content", "")), encoding="utf-8")
            return f"note {action}d: {path.relative_to(self.root).as_posix()}"
        if action == "delete":
            path = self._note_path(str(args.get("path", "")))
            if not path.is_file():
                return "note not found"
            path.unlink()
            self._remove_empty_parents(path.parent)
            return f"note deleted: {path.relative_to(self.root).as_posix()}"
        return "action must be list, read, create, update, or delete"

    def _list(self, raw_path: str) -> str:
        directory = self._directory_path(raw_path)
        if not directory.is_dir():
            return "notes directory not found"
        entries = sorted(
            path.relative_to(self.root).as_posix()
            for path in directory.rglob("*.md")
            if path.is_file()
        )
        return "\n".join(entries) if entries else "no notes found"

    def _note_path(self, raw_path: str) -> Path:
        if not raw_path:
            raise ValueError("note path is required")
        relative = self._safe_relative(raw_path)
        if relative.suffix.lower() != ".md":
            relative = relative.with_suffix(".md")
        return self._inside_root(relative)

    def _directory_path(self, raw_path: str) -> Path:
        return self.root if not raw_path else self._inside_root(self._safe_relative(raw_path))

    def _inside_root(self, relative: Path) -> Path:
        candidate = self.root / relative
        if not candidate.resolve().is_relative_to(self.root):
            raise ValueError("path must stay inside the notes directory")
        return candidate

    @staticmethod
    def _safe_relative(raw_path: str) -> Path:
        path = PurePosixPath(raw_path.replace("\\", "/"))
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("path must stay inside the notes directory")
        return Path(*path.parts)

    def _remove_empty_parents(self, directory: Path) -> None:
        while directory != self.root:
            try:
                directory.rmdir()
            except OSError:
                break
            directory = directory.parent


NoteAction = Literal["list", "read", "create", "update", "delete"]


async def manage_notes(
    ctx: RunContext[RunDeps],
    action: NoteAction,
    path: str | None = None,
    content: str | None = None,
) -> str:
    """Manage shared Markdown notes and todo lists. Use nested paths to organize notes.
    List or read existing notes; create, replace, or delete a note when the user asks.

    Args:
        action: what to do with the notes
        path: relative path such as todos/home.md; optional only for list
        content: complete Markdown content for create or update
    """
    return await ctx.deps.tools.notes.manage(
        {"action": action, "path": path or "", "content": content or ""}
    )


tool = Tool(manage_notes, require_parameter_descriptions=True)
