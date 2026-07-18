# agent — context

The `agent` service runs the LLM loop, its tools, and conversation persistence.
This file is the service's glossary: the load-bearing terms, defined once so the
code and the skills use one word per concept.

## Glossary

- **Attribution** — assigning each conversation turn to the speaker responsible
  for it. A user turn is attributed to its own `speaker_id`; the agent's reply is
  attributed to the user it answered (the most recent user turn). The rule lives
  in `attribute_turns` (`memory.py`), separate from the code that persists turns.
  Not "grouping" — grouping is the mechanism, attribution is the meaning.
