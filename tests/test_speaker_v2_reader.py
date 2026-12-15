"""Speaker-ID v2 transcript reader: claim verification + per-turn text signals."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from legtrack_media.speakers.v2.reader import (
    ReaderUnavailableError,
    _parse_cli,
    build_prompts,
    ext_identity,
    leg_identity,
    read_claims,
    reader_enabled,
    reader_label,
    resolve_leg,
    verify,
)
from legtrack_media.speakers.v2.signals import merge_llm, merge_spellings, regex_signals

LEGS = [
    {"id": "11111111-1111-1111-1111-111111111111", "full_name": "Jane Tucker", "chamber": "senate"},
    {"id": "22222222-2222-2222-2222-222222222222", "full_name": "John Smith", "chamber": "house"},
    {"id": "33333333-3333-3333-3333-333333333333", "full_name": "Mary Smith", "chamber": "house"},
]
WIT = ["Paula Stone"]


def seg(idx, text, start=None, dur=6000, label="A"):
    start = idx * 10_000 if start is None else start
    return SimpleNamespace(idx=idx, start_ms=start, end_ms=start + dur, text=text,
                           diarization_label=label, source_method="unknown")


TURNS = [
    seg(0, "Thank you. Senator Tucker, you're recognized."),
    seg(1, "Thank you Mister Chair, I have a question about the fiscal note."),
    seg(2, "Good morning. My name is Paula Stone with the Department of Health."),
    seg(3, "Representative Smith, thank you for that question."),
    seg(4, "We can follow up on that."),
    seg(5, "Hi, this is Robert Jones, I live in Little Rock and oppose the bill."),
]


def claim(turn, name, cue_turn, cue, role="legislator"):
    return {"turn": turn, "name": name, "role": role, "cue_turn": cue_turn, "cue": cue}


def test_verified_claim_is_accepted_with_a_stable_identity():
    ok, bad = verify([claim(1, "Jane Tucker", 0, "Senator Tucker, you're recognized")], TURNS, LEGS, WIT, [])
    assert bad == {}
    assert ok[1]["identity"].key == "leg:11111111-1111-1111-1111-111111111111"
    assert ok[1]["identity"].display_name == "Jane Tucker"


def test_cue_must_appear_verbatim_in_the_cited_turn():
    ok, bad = verify([claim(1, "Jane Tucker", 1, "Senator Tucker, you're recognized")], TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"cue_not_found": 1}


def test_cue_turn_must_be_within_two_turns():
    ok, bad = verify([claim(4, "Jane Tucker", 0, "Senator Tucker, you're recognized")], TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"cue_far": 1}


def test_name_must_appear_in_the_cue():
    ok, bad = verify([claim(1, "Jane Tucker", 1, "I have a question about the fiscal note")], TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"name_not_in_cue": 1}


def test_address_then_self_is_not_a_recognition():
    # "Senator Tucker, I just have a question" is the speaker addressing Tucker.
    turns = [seg(0, "Thank you. Senator Tucker, I just have a quick question for the presenter."),
             seg(1, "Sure, go ahead with your question please.")]
    c = claim(1, "Jane Tucker", 0, "Senator Tucker, I just have a quick question")
    ok, bad = verify([c], turns, LEGS, WIT, [])
    assert ok == {} and bad == {"address_then_self": 1}
    # Same words cited in the claimed turn itself: not this guard's business.
    ok, bad = verify([claim(0, "Jane Tucker", 0, "Senator Tucker, I just have a quick question")],
                     turns, LEGS, WIT, [])
    assert 0 in ok and bad == {}
    # A real recognition still passes.
    ok, bad = verify([claim(1, "Jane Tucker", 0, "Senator Tucker, you're recognized")], TURNS, LEGS, WIT, [])
    assert 1 in ok


def test_ambiguous_surname_refuses():
    ok, bad = verify([claim(2, "Representative Smith", 3, "Representative Smith, thank you for that")],
                     TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"unresolved": 1}
    assert resolve_leg("Smith", LEGS) is None
    assert resolve_leg("Rep. John Smith", LEGS)["full_name"] == "John Smith"


def test_first_name_the_cue_never_says_does_not_settle_an_ambiguous_surname():
    # the reader filled in "John" from the roster; the cue only says "Smith"
    ok, bad = verify([claim(4, "John Smith", 3, "Representative Smith, thank you for that")],
                     TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"ambiguous_surname": 1}
    turns = [*TURNS, seg(6, "Representative John Smith, you are recognized."), seg(7, "Thank you.")]
    ok, bad = verify([claim(7, "John Smith", 6, "Representative John Smith, you are recognized")],
                     turns, LEGS, WIT, [])
    assert bad == {} and ok[7]["identity"].display_name == "John Smith"
    # a chamber title narrows the pool: only one Smith sits in the Senate
    legs = [*LEGS[:2], {**LEGS[2], "chamber": "senate"}]
    ok, bad = verify([claim(4, "John Smith", 3, "Representative Smith, thank you for that")],
                     TURNS, legs, WIT, [])
    assert bad == {} and ok[4]["identity"].display_name == "John Smith"
    # a middle name the roster leads with an initial for still counts when spoken
    legs = [{"id": "44444444-4444-4444-4444-444444444444", "full_name": "R. Scott Richardson", "chamber": "house",
             "first_name": "R. Scott", "last_name": "Richardson"},
            {"id": "55555555-5555-5555-5555-555555555555", "full_name": "Jay Richardson", "chamber": "house"}]
    turns = [seg(0, "Representative Scott Richardson, you are recognized."), seg(1, "Thank you, Chair.")]
    ok, bad = verify([claim(1, "R. Scott Richardson", 0, "Representative Scott Richardson, you are recognized")],
                     turns, legs, WIT, [])
    assert bad == {} and ok[1]["identity"].display_name == "R. Scott Richardson"


def test_multi_word_surnames_and_suffixes_resolve():
    legs = [*LEGS,
            {"id": "44444444-4444-4444-4444-444444444444", "full_name": "Megan Gonzales Worthen", "chamber": "house"},
            {"id": "55555555-5555-5555-5555-555555555555", "full_name": "Jimmy Hickey, Jr.", "chamber": "senate"}]
    gw = "Megan Gonzales Worthen"
    assert resolve_leg("Representative Worthen", legs)["full_name"] == gw
    assert resolve_leg("Rep. Megan Gonzales Worthen", legs)["full_name"] == gw
    assert resolve_leg("Rep. Gonzales Worthen", legs)["full_name"] == gw  # no first name spoken
    assert resolve_leg("Rep. Gonzalez Worthen", legs)["full_name"] == gw  # one-letter slip
    assert resolve_leg("Rep. Gonzalez Werthan", legs) is None  # two slips: too far
    assert resolve_leg("Senator Hickey", legs)["full_name"] == "Jimmy Hickey, Jr."
    assert resolve_leg("Sen. Hickey, Jr", legs)["full_name"] == "Jimmy Hickey, Jr."
    # first_name/last_name columns win when the roster carries them
    split = [{"id": "6", "full_name": "Jana Della Rosa", "first_name": "Jana", "last_name": "Della Rosa"}]
    assert resolve_leg("Rep. Della Rosa", split)["id"] == "6"
    assert resolve_leg("Rep. Rosa", split)["id"] == "6"


def test_external_resolves_to_the_witness_list_spelling():
    ok, _ = verify([claim(2, "Paula Stone", 2, "My name is Paula Stone with the Department", "witness")],
                   TURNS, LEGS, WIT, [])
    assert ok[2]["identity"].key == "ext:paula stone"


def test_unlisted_external_needs_a_full_name_spoken_in_the_cue():
    ok, _ = verify([claim(5, "Robert Jones", 5, "this is Robert Jones, I live in Little Rock", "other")],
                   TURNS, LEGS, WIT, [])
    assert ok[5]["identity"].display_name == "Robert Jones"
    ok, bad = verify([claim(5, "Jones", 5, "this is Robert Jones, I live in Little Rock", "other")],
                     TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"unresolved": 1}


def test_turn_claimed_for_two_people_is_dropped():
    ok, bad = verify([
        claim(1, "Jane Tucker", 0, "Senator Tucker, you're recognized"),
        claim(1, "Paula Stone", 2, "My name is Paula Stone with the Department", "witness"),
    ], TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"conflict": 1}


def test_malformed_claims_are_counted_not_raised():
    ok, bad = verify([{"turn": "x"}, {"name": "Jane"}], TURNS, LEGS, WIT, [])
    assert ok == {} and bad == {"malformed": 2}


def test_regex_signals_recognition_and_self_intro():
    rows, ids = regex_signals(TURNS, LEGS, WIT, [])
    tucker = "leg:11111111-1111-1111-1111-111111111111"
    assert rows[1]["text"] == tucker and not rows[1]["intro"]
    assert rows[2]["intro"] == rows[2]["text"] == "ext:paula stone"
    assert ids[tucker].legislator_id == "11111111-1111-1111-1111-111111111111"


def test_recognition_needs_the_next_turn_to_follow_closely():
    turns = [seg(0, "Senator Tucker, you're recognized.", start=0, dur=3000),
             seg(1, "Thank you.", start=9000)]
    rows, _ = regex_signals(turns, LEGS, WIT, [])
    assert 1 not in rows


def test_llm_agrees_with_this_is_and_a_disagreement_blanks_the_turn():
    rows, ids = regex_signals(TURNS, LEGS, WIT, [])
    ok, _ = verify([
        claim(1, "Jane Tucker", 0, "Senator Tucker, you're recognized"),               # agrees
        claim(2, "Jane Tucker", 0, "Senator Tucker, you're recognized"),               # disagrees with intro
        claim(5, "Robert Jones", 5, "this is Robert Jones, I live in Little Rock", "other"),  # agrees with explicit intro
    ], TURNS, LEGS, WIT, [])
    st = merge_llm(rows, ids, ok)
    assert st["llm_agreed"] == 2 and st["llm_disagreed"] == 1 and st["llm_filled"] == 0
    assert rows[2] == {"text": "", "intro": ""}
    assert rows[5]["intro"] == rows[5]["text"] == "ext:robert jones"
    assert not rows[1]["intro"]  # cue in another turn: not a self-introduction


async def test_failed_chunk_is_skipped():
    calls = []

    async def complete(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return {"turns": [{"turn": 1}]}, {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}

    claims, st = await read_claims(["p1", "p2"], complete)
    assert claims == [{"turn": 1}]
    assert st["chunks_failed"] == 1 and st["usage"]["total_tokens"] == 12


async def test_reader_unavailable_stops_the_read_instead_of_skipping_a_chunk():
    async def complete(prompt):
        raise ReaderUnavailableError("cap")

    with pytest.raises(ReaderUnavailableError):
        await read_claims(["p1", "p2"], complete)


def _cli(result, **kw):
    return json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": result,
                       "usage": {"input_tokens": 3, "cache_creation_input_tokens": 100,
                                 "cache_read_input_tokens": 7, "output_tokens": 20}, **kw}).encode()


def test_claude_cli_reply_parses_like_openrouter():
    d, u = _parse_cli(_cli('Here: {"turns": [{"turn": 1, "name": "Jane Tucker"}]}'))
    assert d == {"turns": [{"turn": 1, "name": "Jane Tucker"}]}
    assert u == {"prompt_tokens": 110, "completion_tokens": 20, "total_tokens": 130}


def test_claude_cli_usage_cap_is_unavailable_and_rate_limit_is_busy():
    with pytest.raises(ReaderUnavailableError):
        _parse_cli(_cli("Claude AI usage limit reached|1761000000", is_error=True))
    with pytest.raises(RuntimeError, match="busy"):
        _parse_cli(_cli("API Error: 429 rate limit", is_error=True, api_error_status=429))
    with pytest.raises(ValueError):
        _parse_cli(_cli("no json here"))


def test_reader_backend_switch_defaults_to_openrouter():
    s = SimpleNamespace(openrouter_api_key="", speaker_v2_llm_model="m", speaker_v2_claude_model="haiku")
    assert not reader_enabled(s) and reader_label(s) == "m"
    s.speaker_v2_reader = "claude_cli"
    assert reader_enabled(s) and reader_label(s) == "claude_cli:haiku"


def test_prompts_chunk_with_overlap():
    turns = [seg(i, f"turn {i}") for i in range(400)]
    hearing = SimpleNamespace(title="Senate Health", date="2026-01-01")
    ps = build_prompts(hearing, turns, LEGS, {LEGS[0]["id"]}, [{"name": "Paula Stone", "title": None, "org": "DOH"}])
    assert len(ps) == 2
    assert "[349] A" in ps[0] and "[325] A" in ps[1] and "[324] A" not in ps[1]
    assert "Sen. Jane Tucker; --; Rep. John Smith" in ps[0]
    assert "- Paula Stone, DOH" in ps[0]


async def test_read_hearing_claims_rereads_a_silent_tail():
    from types import SimpleNamespace

    from legtrack_media.speakers.v2.reader import read_hearing_claims

    turns = [SimpleNamespace(idx=i, start_ms=i * 1000, end_ms=i * 1000 + 900, diarization_label="A", text=f"t{i}")
             for i in range(200)]
    calls = []

    async def complete(p):
        calls.append(p)
        if len(calls) == 1:  # the long chunk only claims early turns
            return {"turns": [{"turn": 5, "name": "X"}]}, {"prompt_tokens": 10}
        return {"turns": [{"turn": 150, "name": "Y"}] if "[150]" in p else []}, {"prompt_tokens": 1}

    claims, st = await read_hearing_claims(SimpleNamespace(title="T", date="2026-01-01"), turns, [], set(), [],
                                           complete)
    assert st["tail_chunks"] >= 2 and len(calls) == 1 + st["tail_chunks"]
    assert "[6]" in calls[1] and "[5]" not in calls[1]
    assert {c["turn"] for c in claims} == {5, 150}
    assert st["usage"]["prompt_tokens"] == 10 + st["tail_chunks"]


async def test_read_hearing_claims_no_tail_when_claims_reach_the_end():
    from types import SimpleNamespace

    from legtrack_media.speakers.v2.reader import read_hearing_claims

    turns = [SimpleNamespace(idx=i, start_ms=i * 1000, end_ms=i * 1000 + 900, diarization_label="A", text="x")
             for i in range(200)]

    async def complete(p):
        return {"turns": [{"turn": 190, "name": "X"}]}, {}

    claims, st = await read_hearing_claims(SimpleNamespace(title="T", date=""), turns, [], set(), [], complete)
    assert "tail_chunks" not in st and len(claims) == 1


async def test_read_hearing_claims_rereads_a_failed_chunk_in_pieces():
    from types import SimpleNamespace

    from legtrack_media.speakers.v2.reader import read_hearing_claims

    turns = [SimpleNamespace(idx=i, start_ms=i * 1000, end_ms=i * 1000 + 900, diarization_label="A", text=f"t{i}")
             for i in range(60)]
    calls = []

    async def complete(p):
        calls.append(p)
        if len(calls) == 1:  # the whole-hearing chunk fails (e.g. a truncated reply)
            raise ValueError("truncated")
        return {"turns": [{"turn": 30, "name": "Y"}] if "[30]" in p else []}, {}

    claims, st = await read_hearing_claims(SimpleNamespace(title="T", date=""), turns, [], set(), [], complete)
    assert st["chunks_failed"] == 1 and st["tail_chunks"] == 1
    assert "[0]" in calls[1] and "[59]" in calls[1]
    assert [c["turn"] for c in claims] == [30]


def test_merge_spellings_joins_one_witness_spelled_two_ways():
    aikens, aikins = ext_identity("Michael Aikens"), ext_identity("Michael Aikins")
    other = ext_identity("Michelle Atkins")  # different first name: never merged
    smith = leg_identity(LEGS[1])
    ids = {i.key: i for i in (aikens, aikins, other, smith)}
    rows = {1: {"text": aikens.key, "intro": aikens.key}, 2: {"text": aikens.key, "intro": ""},
            3: {"text": aikins.key, "intro": aikins.key}, 4: {"text": other.key, "intro": ""},
            5: {"text": smith.key, "intro": ""}}
    assert merge_spellings(rows, ids) == 1
    assert {r["text"] for i, r in rows.items() if i <= 3} == {aikens.key}  # most cues wins
    assert rows[3]["intro"] == aikens.key
    assert rows[4]["text"] == other.key and rows[5]["text"] == smith.key


def test_merge_spellings_prefers_a_vetted_spelling():
    aikens, aikins = ext_identity("Michael Aikens"), ext_identity("Michael Aikins")
    ids = {aikens.key: aikens, aikins.key: aikins}
    rows = {1: {"text": aikens.key, "intro": ""}, 2: {"text": aikens.key, "intro": ""},
            3: {"text": aikins.key, "intro": ""}}
    assert merge_spellings(rows, ids, ["Michael Aikins"]) == 1
    assert {r["text"] for r in rows.values()} == {aikins.key}
