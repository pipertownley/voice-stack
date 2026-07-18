# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

This repo is **multi-context**: each service (`audio-pipeline`, `agent`, `memory-service`, `speaker-id-py`, `web-ui`) is its own bounded context with its own glossary. The root `CONTEXT-MAP.md` points at the per-service `CONTEXT.md` files.

## Before exploring, read these

- **`CONTEXT-MAP.md`** at the repo root — it points at one `CONTEXT.md` per service. Read each one relevant to the topic.
- Fall back to a root **`CONTEXT.md`** only if no map exists.
- **`docs/adr/`** — read ADRs that touch the area you're about to work in. For service-scoped decisions, also check `<service>/docs/adr/`.

If any of these files don't exist, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

Multi-context (presence of `CONTEXT-MAP.md` at the root):

```
/
├── CONTEXT-MAP.md
├── docs/adr/                          ← system-wide decisions
├── memory-service/
│   ├── CONTEXT.md
│   └── docs/adr/                      ← service-specific decisions
├── speaker-id-py/
│   ├── CONTEXT.md
│   └── docs/adr/
├── agent/
│   └── CONTEXT.md
├── audio-pipeline/
│   └── CONTEXT.md
└── web-ui/
    └── CONTEXT.md
```

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in the relevant service's `CONTEXT.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal — either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0007 (event-sourced orders) — but worth reopening because…_
