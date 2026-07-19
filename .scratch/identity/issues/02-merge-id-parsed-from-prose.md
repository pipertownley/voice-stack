# The canonical merge id crosses the seam as English prose

Status: resolved
Type: task

## Resolution (2026-07-19)

Done. A tool handler may return `ToolResult{text, meta}`; the tool loop
(`agent/llm/base.py`, both run_llm and run_llm_stream) lifts `meta` onto the
tool-call record via `_split_tool_result`, and `_finalize_turn` reads
`meta.canonical_id`/`meta.merged` instead of parsing prose. `set_speaker_name`
now carries the canonical id in `meta`; its model-facing text no longer mentions
the merge at all. Meta capture mutation-checked; the model-facing string path is
unchanged for every other tool.

## Problem

When naming merges a speaker, the agent recovers the canonical id by
string-parsing the tool's human-readable return:

    # agent/pipeline.py:36
    return f"speaker named: {name} (merged into {canonical_id})"

    # agent/api.py:70-71
    if "merged into " in result:
        canonical_id = result.split("merged into ")[-1].rstrip(")")

Merge bookkeeping — reassigning turns to the right speaker — rides on the exact
wording of a sentence meant for the model to read. A reword breaks the parse
silently; the turns quietly stop being reassigned.

## Decide

Carry the merge outcome as structured data (canonical_id, merged) back to the
finalize path, not scraped from prose. The tool can still return a sentence for
the model; the bookkeeping should not read it.

## Note (2026-07-18)

Still open, and now purely agent-local. The pipeline owns the memory-graph
follow-through (confirm/merge — issue 05), so the agent no longer needs the
canonical id for memory. It still needs it for two agent-local things: reassign
its in-memory session history, and save *this* turn under the canonical id
(saving under the just-merged-away provisional would recreate it). So the fix is
robustness, not correctness — the prose parse works today, it's just brittle.

Cleanest shape: let a tool handler return a small `ToolResult{text, meta}`; the
tool loop (`agent/llm/base.py`, both run_llm and run_llm_stream) puts `meta` on
the tool-call record; `_finalize_turn` reads `meta.canonical_id`. Touches the
shared tool loop, so land it on its own with the llm tests covering it — not
bolted onto a memory change.
