"""Tests for Markdown-backed shared notes."""

from pathlib import Path

import pytest

from tools.manage_notes import NotesService


@pytest.fixture
def notes(tmp_path: Path) -> NotesService:
    return NotesService(tmp_path / "notes")


@pytest.mark.asyncio
async def test_note_crud_and_nested_listing(notes: NotesService) -> None:
    assert await notes.manage({"action": "create", "path": "todos/home", "content": "- [ ] filters"}) == (
        "note created: todos/home.md"
    )
    assert await notes.manage({"action": "read", "path": "todos/home.md"}) == "- [ ] filters"
    assert await notes.manage({"action": "list"}) == "todos/home.md"
    assert await notes.manage({"action": "update", "path": "todos/home", "content": "- [x] filters"}) == (
        "note updated: todos/home.md"
    )
    assert await notes.manage({"action": "read", "path": "todos/home"}) == "- [x] filters"
    assert await notes.manage({"action": "delete", "path": "todos/home"}) == "note deleted: todos/home.md"
    assert await notes.manage({"action": "list"}) == "no notes found"


@pytest.mark.asyncio
async def test_create_and_update_have_distinct_preconditions(notes: NotesService) -> None:
    assert await notes.manage({"action": "update", "path": "missing", "content": "x"}) == "note not found"
    await notes.manage({"action": "create", "path": "existing", "content": "old"})
    assert await notes.manage({"action": "create", "path": "existing", "content": "new"}) == (
        "note already exists"
    )
    assert await notes.manage({"action": "read", "path": "existing"}) == "old"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["../secret", "/absolute", "folder/../../secret"])
async def test_paths_cannot_escape_notes_root(notes: NotesService, path: str) -> None:
    with pytest.raises(ValueError, match="inside the notes directory"):
        await notes.manage({"action": "create", "path": path, "content": "x"})


@pytest.mark.asyncio
async def test_symlink_cannot_escape_notes_root(notes: NotesService, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (notes.root / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="inside the notes directory"):
        await notes.manage({"action": "create", "path": "escape/secret", "content": "x"})
