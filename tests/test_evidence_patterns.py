"""Pure pattern + gate tests for the M1 text-evidence layer.

Grounded in real AR transcript sample lines (the multi-speaker blobs are the
exact cases the adversarial review proved must be gated out).
"""
from __future__ import annotations

from legtrack_media.speakers.evidence.patterns import (
    ROLL_CALL_MARKERS,
    SEAT_REF,
    SELF_INTRO_NAME,
    extract_self_intro_name,
    find_self_intro,
    is_personal_name,
)


def test_self_intro_matches_sentence_capitalized_real_lines():
    # IGNORECASE is mandatory: real lines are sentence-capitalized.
    assert SELF_INTRO_NAME.search("My name is Paula Stone. I'm with DHS")
    assert SELF_INTRO_NAME.search("Good morning. My name is Hugh McDonnell, Commerce")


def test_extract_truncates_at_clause_boundary():
    assert extract_self_intro_name("Paula Stone. I am with") == "Paula Stone"
    assert extract_self_intro_name("Hugh McDonnell, Secretary") == "Hugh McDonnell"
    assert extract_self_intro_name("Amber Shubert and") == "Amber Shubert"


def test_find_self_intro_happy_paths():
    name, pos = find_self_intro("My name is Paula Stone. I'm with department of human services")
    assert name == "Paula Stone" and pos == 0
    name2, pos2 = find_self_intro("Good morning. My name is Hugh McDonnell, Commerce")
    assert name2 == "Hugh McDonnell" and pos2 == 14


def test_find_self_intro_gates_out_blob_by_position_and_length():
    # A 'my name is' buried deep in a long multi-speaker blob: gated out.
    blob = ("Thank you Mr. Chair. " + ("filler words here. " * 30)
            + "my name is Chris Madison and also Kendricks and Harry spoke")
    assert len(blob) > 300
    assert find_self_intro(blob) is None


def test_find_self_intro_gates_out_second_person_in_same_segment():
    # Short, opens correctly, but names a second person: a blob, not one turn.
    txt = "My name is Jim Hudson, Jessica Moore, both from DFA"
    assert find_self_intro(txt) is None


def test_seat_reference_detected():
    assert SEAT_REF.search("the gentleman from Pulaski is recognized")
    assert SEAT_REF.search("the lady from Benton County")
    assert SEAT_REF.search("the member from district 35")


def test_roll_call_markers_detected():
    assert ROLL_CALL_MARKERS.search("All in favor say aye. All opposed?")
    assert ROLL_CALL_MARKERS.search("We have a pair at the desk")


def test_is_personal_name():
    assert is_personal_name("Paula Stone")
    assert is_personal_name("Hugh McDonnell")
    assert not is_personal_name("Josh")  # single token
    assert not is_personal_name("")


def test_full_names_and_long_single_turns():
    for lead in ("I'm", "I\u2019m", "I am", "My name is", "My name's", "This is"):
        text = "Good morning. " * 10 + lead + " Dr. Cameron Christie. " + "My testimony today. " * 30
        assert find_self_intro(text) == ("Cameron Christie", 140)
    for text in ("I'm here with Dr. Patel", "I'm with WorkEd Consulting", "I'm not Cameron Christie",
                 "My name is Jim Hudson. This is Jane Doe.", "I am Here With Jane Doe",
                 "This is House Bill 123.", "I am Representative Beck.", "This is Senate Resolution 4.",
                 "x " * 81 + "This is Jim Hudson.", "This is a new program."):
        assert find_self_intro(text) is None


def test_direct_witness_intros_and_title_org_extraction():
    from legtrack_media.speakers.evidence.patterns import intro_metadata

    craig = intro_metadata(
        "Craig Smith, Attorney for the Arkansas Department of Health. Committee members, appreciate your time."
    )
    assert craig is not None
    assert craig["stated_name"] == "Craig Smith"
    assert craig["stated_title"] == "Attorney"
    assert craig["stated_org"] == "Arkansas Department of Health"

    mason = intro_metadata("Good morning, Mr. Chair. Mason Bishop with WorkEd Consulting.")
    assert mason is not None
    assert mason["stated_name"] == "Mason Bishop"
    assert mason["stated_org"] == "WorkEd Consulting"

    pascal = intro_metadata(
        "Good morning, committee. I'm Bill Pascal. I'm here in the capacity as the executive director "
        "of the Arkansas Cannabis Industry Association."
    )
    assert pascal is not None
    assert pascal["stated_name"] == "Bill Pascal"
    assert pascal["stated_title"] == "executive director"
    assert pascal["stated_org"] == "Arkansas Cannabis Industry Association"

    # Negative guards: never capture titles/greetings/orgs as person names.
    for bad in (
        "Senator Love, with the Senate Health Committee.",
        "Good Morning, Director of DHS.",
        "Arkansas Department, Director of Health.",
        "Thank you, Mr. Chairman. We have a bill today.",
    ):
        assert find_self_intro(bad) is None
