"""Pure tests for render: a Recall in, prose out. No graph, no network.

render owns every character the agent reads, so the assertions here are the
exact strings — a wording change to the agent-facing context must edit these on
purpose, not slip through. The routing that fills a Recall is pinned against the
real graph in test_contract.py; this file pins only the rendering.
"""

from memory import Fact, Recall, render


def test_render_names_the_speaker_then_lists_facts() -> None:
    prose = render(
        Recall(
            name="Zorpax",
            facts=[
                Fact("WORKS_AS", "lighthouse keeper"),
                Fact("ENJOYS", "competitive whistling"),
            ],
        )
    )
    assert prose == (
        "The speaker's name is Zorpax.\n\n"
        "Known about the speaker:\n"
        "- works as lighthouse keeper\n"
        "- enjoys competitive whistling"
    )


def test_render_facts_without_a_name_omit_the_name_sentence() -> None:
    prose = render(Recall(name=None, facts=[Fact("LIVES_IN", "zathering")]))
    assert prose == "Known about the speaker:\n- lives in zathering"


def test_render_name_only_is_just_the_name_sentence() -> None:
    assert render(Recall(name="Vexil", facts=[])) == "The speaker's name is Vexil."


def test_render_nothing_is_the_empty_string() -> None:
    assert render(Recall(name=None, facts=[])) == ""


def test_render_unknown_relation_falls_back_to_lowercased_type() -> None:
    # A relation outside the vocabulary must not crash render; it lowercases.
    prose = render(Recall(name=None, facts=[Fact("QUANTUM_ENTANGLED_WITH", "a photon")]))
    assert prose == "Known about the speaker:\n- quantum_entangled_with a photon"
