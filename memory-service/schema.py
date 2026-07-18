"""The graph vocabulary — the whole model in one place.

Speakers are nodes. The things they relate to (activities, places, jobs) are
also nodes, shared across the household. The *relationship* carries the
meaning: one Activity{name:"fishing"} node, and each speaker with their own
ENJOYS edge to it. That is the shape the old JSON-blob profile could not
express and the reason for this rebuild.

Relation types are a closed set, defined here. They are interpolated into
Cypher by name (you cannot parameterize a relationship type), so nothing
outside this dict may ever reach that interpolation — the extractor's output
is validated against ALLOWED_RELATIONS before it is used.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Relation:
    phrase: str  # how it reads in recall text: "<name> <phrase> <object>"
    single_valued: bool  # True: a new assertion replaces the old (one job at a time)


# The relationship vocabulary. Keys are the Neo4j relationship types.
RELATIONS: dict[str, Relation] = {
    "ENJOYS": Relation("enjoys", single_valued=False),
    "DISLIKES": Relation("dislikes", single_valued=False),
    "INTERESTED_IN": Relation("is interested in", single_valued=False),
    "KNOWS": Relation("knows", single_valued=False),
    "HAS": Relation("has", single_valued=False),
    "WORKS_AS": Relation("works as", single_valued=True),
    "LIVES_IN": Relation("lives in", single_valued=True),
}

ALLOWED_RELATIONS = frozenset(RELATIONS)
SINGLE_VALUED = frozenset(r for r, meta in RELATIONS.items() if meta.single_valued)

# Ambient relations surface in every recall, with no topic — they color any
# conversation. Location does; a job or a hobby does not, so those stay
# topic-gated. Deliberately just LIVES_IN: recall is topic-scoped by default,
# and this is the one standing exception, not a list that wants to grow.
AMBIENT_RELATIONS = frozenset({"LIVES_IN"})

# Entity kinds are advisory — a label for the shared node, guiding both the
# extractor and readback. Not validated as strictly as relations because they
# never touch Cypher structure, only a property value.
ENTITY_KINDS = ("activity", "occupation", "place", "topic", "person", "thing")

# The kind a relation's object is when the caller doesn't say. Lets the agent's
# explicit-assert tool send just a relation and an object; the extractor always
# provides a kind itself.
DEFAULT_KIND = {
    "WORKS_AS": "occupation",
    "LIVES_IN": "place",
    "ENJOYS": "activity",
    "DISLIKES": "activity",
    "INTERESTED_IN": "topic",
    "KNOWS": "person",
    "HAS": "thing",
}


def entity_key(name: str) -> str:
    """Stable identity for a shared world node — the normalized name alone.

    Keyed on name, not (kind, name): the extractor labels the same real-world
    thing with different kinds on different runs ("licorice" as food once, thing
    another), and keying on kind too would fragment it into separate nodes —
    which quietly breaks "who else here likes X", the whole point of a shared
    node. Kind is a descriptor stored on the node, not part of its identity.
    Lowercased so "Fishing" and "fishing" are one thing.
    """
    return name.strip().lower()
