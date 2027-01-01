from tools.manage_notes import manage_notes


async def test_manage_notes_maps_absent_arguments_to_empty_strings(deps, ctx):
    """NotesService reads a dict of strings. None from an unfilled optional
    argument would become the string 'None' and create a note called None.md."""
    seen = {}

    async def manage(args):
        seen.update(args)
        return "no notes found"

    deps.tools.notes.manage = manage

    await manage_notes(ctx, action="list")

    assert seen == {"action": "list", "path": "", "content": ""}
