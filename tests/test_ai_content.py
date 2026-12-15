"""Core AI content gates (specs/core-ai-content.md, specs/clip-feed.md).

The moments cases port stategov-app's gate.test.ts. One deliberate change:
the legacy gate named a speaker above a 0.85 confidence bar; the core reads
the public transcript and names only verified (person-confirmed) speakers.
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from legtrack_media.ai_content import budget, handoff, moments, recaps, sweep
from legtrack_media.ai_content.llm import Completion
from legtrack_media.ai_content.transcript import (
    PromptSegment,
    PromptTranscript,
    fold_segments,
    unidentified_label,
)
from legtrack_media.schemas import PublishedSpeakerOut

LEG = uuid.UUID("22222222-2222-2222-2222-222222222222")
EXT = uuid.UUID("33333333-3333-3333-3333-333333333333")


def seg(i: int, **over) -> PromptSegment:
    base = dict(
        num=i, idx=i + 100, start_ms=i * 20_000, end_ms=i * 20_000 + 19_000,
        text=f"Words spoken in segment {i}.", label="Unidentified speaker A",
    )
    base.update(over)
    return PromptSegment(**base)


def verified(i: int, name: str, *, legislator_id=None, external_speaker_id=None, **over) -> PromptSegment:
    return seg(i, label=name, verified_name=name, source_method="manual",
               legislator_id=legislator_id, external_speaker_id=external_speaker_id, **over)


def mapping(segs: list[PromptSegment]) -> dict[int, PromptSegment]:
    return {s.num: s for s in segs}


def moment(**over) -> dict:
    m = dict(title="Discussion of the appeals timeline", kind="bill_discussion", bill=None,
             disposition=None, start_seg=0, end_seg=2, score=0.8, why="test")
    m.update(over)
    return m


def gate(segs, proposals, cap=8):
    return moments.gate_moments(mapping(segs), {"moments": proposals}, cap)


# ---------------------------------------------------------------- moments


def test_parse_json_loose():
    assert moments.parse_json_loose('```json\n{"moments": []}\n```') == {"moments": []}
    assert moments.parse_json_loose('Here you go: {"a": 1} thanks') == {"a": 1}
    assert moments.parse_json_loose("nothing") is None


def test_quote_and_anchors_from_real_segments():
    segs = [seg(0), seg(1), seg(2)]
    out, _ = gate(segs, [moment()])
    assert len(out) == 1
    m = out[0]
    assert m.quote == "Words spoken in segment 0. Words spoken in segment 1. Words spoken in segment 2."
    assert (m.start_ms, m.end_ms) == (0, 59_000)
    assert (m.seg_start_idx, m.seg_end_idx) == (100, 102)


def test_ghost_range_dropped():
    out, meta = gate([seg(0), seg(1)], [moment(start_seg=0, end_seg=5)])
    assert out == [] and meta.ghost_seg_dropped == 1


def test_span_bounds():
    short = [seg(0, end_ms=5_000)]
    out, meta = gate(short, [moment(start_seg=0, end_seg=0)])
    assert out == [] and meta.span_dropped == 1
    long = [seg(i) for i in range(20)]
    out, meta = gate(long, [moment(start_seg=0, end_seg=19)])
    assert out == [] and meta.span_dropped == 1


def test_verified_speaker_named():
    segs = [verified(i, "Missy Irvin", legislator_id=LEG) for i in range(3)]
    out, _ = gate(segs, [moment(kind="member_remarks", title="Remarks on eligibility")])
    assert out[0].legislator_id == LEG
    assert out[0].speaker_confidence == 1.0
    assert out[0].source_method == "manual"


def test_unverified_member_remarks_held():
    segs = [seg(i, police_name="Missy Irvin") for i in range(3)]
    out, meta = gate(segs, [moment(kind="member_remarks")])
    assert out == [] and meta.unnamed_held == 1


def test_unnamed_when_no_identity_holds_half():
    segs = [verified(0, "Missy Irvin", legislator_id=LEG), seg(1), seg(2)]
    out, _ = gate(segs, [moment(kind="testimony", title="Testimony on the rule")])
    assert out[0].legislator_id is None and out[0].source_method == "unknown"


def test_bill_tokens():
    assert moments.normalize_bill_token("hb 1004") == "HB1004"
    assert moments.normalize_bill_token("SB.42") == "SB42"
    assert moments.normalize_bill_token("HB 0012") == "HB12"
    assert moments.normalize_bill_token("the budget") is None
    assert moments.bill_said_in_text("HB1004", "we take up HB 1004 today")
    assert moments.bill_said_in_text("HB1004", "we take up House Bill No. 1004 today")
    assert not moments.bill_said_in_text("HB1004", "we take up the housing bill today")


def test_unverifiable_bill_dropped_moment_kept():
    out, meta = gate([seg(0), seg(1), seg(2)], [moment(bill="HB1004")])
    assert out[0].bill is None and meta.bills_dropped == 1


def test_said_bill_kept():
    segs = [seg(0, text="Members, we take up HB 1004."), seg(1), seg(2)]
    out, _ = gate(segs, [moment(bill="hb 1004")])
    assert out[0].bill == "HB1004"


def test_characterized_titles():
    for bad in ["Ladyman grilled on delays", "Chair slams agency response", "Heated exchange over budget",
                "Gotcha moment on the floor", "Senator destroys witness testimony"]:
        assert moments.CHARACTERIZED_TITLE_RE.search(bad)
    assert not moments.CHARACTERIZED_TITLE_RE.search("Rep. Ladyman on the prior-authorization appeals timeline")


def test_characterized_title_falls_back():
    segs = [seg(0, text="We take up HB 1004."), seg(1), seg(2)]
    out, meta = gate(segs, [moment(title="Chair GRILLED over HB 1004 delays", bill="HB1004")])
    assert out[0].title == "Discussion of HB1004" and meta.title_fallbacks == 1


def test_no_safe_fallback_drops():
    out, meta = gate([seg(0), seg(1), seg(2)], [moment(title="Total meltdown in committee", kind="other")])
    assert out == [] and meta.title_dropped == 1


def test_title_dashes_normalized():
    assert moments.normalize_title("Rep. Jones — appeals timeline") == "Rep. Jones, appeals timeline"


def test_fallbacks():
    f = moments.fallback_title
    assert f("disposition", "HB1004", "passed", None) == "Vote on HB1004"
    assert f("disposition", "HB1004", "held", None) == "HB1004 held in committee"
    assert f("member_remarks", "HB1004", None, "Rep. Jones") == "Rep. Jones on HB1004"
    assert f("member_remarks", None, None, "Rep. Jones") == "Remarks by Rep. Jones"
    assert f("testimony", "SB2", None, "Jane Doe") == "Jane Doe: testimony on SB2"
    assert f("bill_discussion", None, None, None) is None
    assert f("other", None, None, None) is None


def _irvin(verified_: bool) -> PromptSegment:
    text = "Just have a quick question about the eligibility rules."
    if verified_:
        return verified(0, "Missy Irvin", legislator_id=LEG, text=text)
    return seg(0, police_name="Missy Irvin", text=text)


STONE = [verified(i, "Paula Stone", external_speaker_id=EXT) for i in (1, 2)]


def test_police_strips_unspoken_honorific():
    segs = [_irvin(True), *STONE]
    rt = " ".join(s.text for s in segs)
    assert moments.police_title_names("Rep. Missy Irvin asks about eligibility", segs, rt) == "Missy Irvin asks about eligibility"
    assert moments.police_title_names("Sen. Irvin asks about eligibility", segs, rt) == "Missy Irvin asks about eligibility"


def test_police_keeps_spoken_honorific():
    segs = [_irvin(True), *STONE]
    rt = "The chair recognizes Senator Irvin for a question. " + " ".join(s.text for s in segs)
    assert moments.police_title_names("Sen. Irvin asks about eligibility", segs, rt) == "Sen. Irvin asks about eligibility"


def test_police_rejects_unverified_named_speaker():
    segs = [_irvin(False), *STONE]
    rt = " ".join(s.text for s in segs)
    assert moments.police_title_names("Missy Irvin asks about eligibility", segs, rt) is None


def test_police_bare_last_name_and_untouched():
    segs = [_irvin(True), *STONE]
    rt = " ".join(s.text for s in segs)
    assert moments.police_title_names("Irvin asks about eligibility", segs, rt) == "Missy Irvin asks about eligibility"
    assert moments.police_title_names("Discussion of the emergency rule", segs, "text") == "Discussion of the emergency rule"


def test_end_to_end_unverified_title_falls_back():
    segs = [_irvin(False), *STONE]
    out, meta = gate(segs, [{"title": "Missy Irvin asks about hospital eligibility", "kind": "testimony",
                             "start_seg": 0, "end_seg": 2, "score": 0.7}])
    assert out[0].title == "Testimony from Paula Stone" and meta.title_fallbacks == 1


def test_overlap_dedup():
    segs = [seg(i) for i in range(6)]
    out, meta = gate(segs, [
        moment(start_seg=0, end_seg=3, score=0.9, title="Winner discussion of the item"),
        moment(start_seg=1, end_seg=4, score=0.65, title="Loser discussion of the item"),
    ])
    assert [m.title for m in out] == ["Winner discussion of the item"] and meta.overlap_dropped == 1


def test_cap_keeps_top_scores_in_hearing_order():
    segs = [seg(i) for i in range(12)]
    props = [moment(start_seg=s, end_seg=s + 1, score=sc, title=f"Discussion item {i}")
             for i, (s, sc) in zip("abcd", zip([0, 3, 6, 9], [0.6, 0.9, 0.8, 0.7], strict=True), strict=True)]
    out, _ = gate(segs, props, cap=3)
    assert [m.title for m in out] == ["Discussion item b", "Discussion item c", "Discussion item d"]


def test_score_clamp_and_kind_default():
    out, _ = gate([seg(0), seg(1), seg(2)], [moment(score=7, kind="fireworks", title="Committee agenda item one")])
    assert out[0].score == 1.0 and out[0].kind == "other"


def test_low_score_dropped():
    out, meta = gate([seg(0), seg(1), seg(2)], [moment(score=0.4, title="Approval of the minutes")])
    assert out == [] and meta.score_dropped == 1


def test_bill_filled_from_range_when_model_gives_none():
    segs = [seg(0, text="Next is Senate Bill No. 359 by Senator Hill."), seg(1), seg(2)]
    out, _ = gate(segs, [moment(bill=None)])
    assert out[0].bill == "SB359"
    two = [seg(0, text="We take up HB 1004 and HB 1005 together."), seg(1), seg(2)]
    out, _ = gate(two, [moment(bill=None)])
    assert out[0].bill is None
    assert moments.normalize_bill_token("Senate Bill 359") == "SB359"
    assert moments.normalize_bill_token("Senate Bill 359 and more") is None
    grouped = [seg(0, text="We take up House Bill 1,004 today."), seg(1), seg(2)]
    out, _ = gate(grouped, [moment(bill="HB1004")])
    assert out[0].bill is None
    assert moments.bills_said("House Bill 1,004") == []


def test_title_bills_and_numbers_must_be_said():
    segs = [seg(0, text="We take up HB 1004, which costs $50 million. Four witnesses."), seg(1), seg(2)]
    for good in ["HB1004 would cost $50 million", "HB1004 would cost $50M", "Four witnesses back HB1004",
                 "House Bill 1,004 would cost $50 million"]:
        ok, _ = gate(segs, [moment(title=good, bill="HB1004")])
        assert ok[0].title == good
    for bad in ["HB2000 would cost $50 million", "HB1004 would cost $70 million", "HB1004 would cost $50 billion",
                "HB1004 would cost $50", "Three witnesses back HB1004", "Senate Bill 1,004 would cost $50 million"]:
        out, meta = gate(segs, [moment(title=bad, bill="HB1004")])
        assert out[0].title == "Discussion of HB1004" and meta.title_fallbacks == 1


def test_quote_ends_at_a_sentence():
    sentence = "The audit found twelve problems in the district. "
    text = sentence * 20
    q = moments.clip_quote(text.strip())
    assert len(q) <= moments.MAX_QUOTE_CHARS and q.endswith("district.")
    abbrev = ("Thanks to Sen. Hill for the work on this. " * 12 + "We heard from Sen. " + "word " * 200).strip()
    q = moments.clip_quote(abbrev)
    assert q.endswith("on this.")
    short_first = ("A" * 170 + " ends here. " + "word " * 200).strip()
    assert moments.clip_quote(short_first).endswith("ends here.")
    words = "word " * 200
    q = moments.clip_quote(words.strip())
    assert len(q) <= moments.MAX_QUOTE_CHARS and q.endswith("word")


def test_clock():
    from legtrack_media.ai_content.transcript import clock
    assert clock(0) == "0:00" and clock(65_400) == "1:05" and clock(3_723_000) == "1:02:03"


def test_non_official():
    assert moments.is_non_official("ARKANSAS BOYS STATE MOCK SESSION")
    assert not moments.is_non_official("HOUSE COMMITTEE ON EDUCATION")


# ---------------------------------------------------------------- fold


def test_fold_names_only_verified():
    rows = [
        SimpleNamespace(idx=0, start_ms=0, end_ms=1000, text="Call to order.", diarization_label="A",
                        legislator_id=LEG, external_speaker_id=None, source_method="manual"),
        SimpleNamespace(idx=1, start_ms=1000, end_ms=2000, text="Thank you.", diarization_label="B",
                        legislator_id=LEG, external_speaker_id=None, source_method="speaker_v2"),
        SimpleNamespace(idx=2, start_ms=2000, end_ms=3000, text="  ", diarization_label="C",
                        legislator_id=None, external_speaker_id=None, source_method="unknown"),
        SimpleNamespace(idx=3, start_ms=3000, end_ms=4000, text="Question.", diarization_label="Speaker D",
                        legislator_id=LEG, external_speaker_id=None, source_method="voice_match"),
    ]

    def namer(lid, eid, method, label):
        if method == "manual":
            return PublishedSpeakerOut(name="Jeff Wardlaw", legislator_id=lid, verified=True)
        if method == "speaker_v2":
            return PublishedSpeakerOut(name="Jeff Wardlaw", legislator_id=lid, verified=False)
        return None

    pt = fold_segments(rows, namer, lambda lid, eid: "Jeff Wardlaw" if lid else None)
    assert pt.text.splitlines() == [
        "[0] 0:00 Jeff Wardlaw: Call to order.",
        "[1] 0:01 Unidentified speaker B: Thank you.",
        "[3] 0:03 Unidentified speaker D: Question.",
    ]
    assert pt.segments[0].verified_name == "Jeff Wardlaw" and pt.segments[0].legislator_id == LEG
    assert pt.segments[1].verified_name is None and pt.segments[1].police_name == "Jeff Wardlaw"
    assert pt.segments[1].legislator_id is None
    assert pt.segments[3].police_name == "Jeff Wardlaw"
    assert 2 not in pt.segments
    assert unidentified_label(None) == "Unidentified speaker"


# ---------------------------------------------------------------- recaps


def recap_segs() -> list[PromptSegment]:
    return [
        verified(0, "Jeff Wardlaw", legislator_id=LEG, text="We will call this meeting to order. First up is House Bill 1004."),
        seg(1, text="Thank you, Mr. Chair. HB 1004 changes the appeals deadline from 30 days to 45 days.", police_name="Paula Stone"),
        seg(2, text="Motion for a do pass. All in favor say aye. The bill passes."),
        seg(3, text="Senator Irvin, you're recognized for a question about Medicaid."),
    ]


def test_recap_keeps_grounded_sentences():
    segs = recap_segs()
    parsed = {"sentences": [
        {"text": "Jeff Wardlaw called the meeting to order and took up House Bill 1004.", "segs": [0]},
        {"text": "A witness said HB 1004 changes the appeals deadline from 30 days to 45 days.", "segs": [1]},
        {"text": "The committee gave the bill a do pass recommendation.", "segs": [2]},
    ]}
    out, meta = recaps.gate_recap(mapping(segs), parsed, "HOUSE COMMITTEE ON PUBLIC HEALTH")
    assert meta.kept == 3, meta.line()
    assert out[1]["citations"] == [{"seg_idx": 101, "start_ms": 20_000, "end_ms": 39_000}]


def test_recap_drops_ungrounded():
    segs = recap_segs()
    m = mapping(segs)
    title = "HOUSE COMMITTEE ON PUBLIC HEALTH"
    cases = {
        "bill_unsaid": ("The committee took up HB 2000.", [0]),
        "number_unsaid": ("The deadline moves to 60 days.", [1]),
        "name_unsaid": ("Representative Smith asked about the deadline.", [1]),
        "unidentified_label": ("Unidentified speaker B explained the bill.", [1]),
        "characterized": ("A heated exchange followed the vote.", [2]),
        "unverified_speaker_named": ("Paula Stone explained the appeals deadline.", [1]),
    }
    for reason, (text, cites) in cases.items():
        got = recaps.check_sentence(text, [m[n] for n in cites], title)
        assert got == reason, (reason, got)
    # An unverified speaker's name said in the cited text is grounded.
    intro = seg(4, text="I'm Paula Stone, director of the appeals office.", police_name="Paula Stone")
    assert recaps.check_sentence("Paula Stone, director of the appeals office, presented.", [intro], title) is None
    # Grounded: honorific and name said in the cited text; a capitalized word in the text.
    assert recaps.check_sentence("Senator Irvin was recognized for a question about Medicaid.", [m[3]], title) is None


def test_recap_capitalized_words_grounded_anywhere_in_the_hearing():
    segs = [
        *recap_segs(),
        seg(4, text="Entergy filed the GAJA rider last spring with Cypress Solar."),
        seg(5, text="We have 4 witnesses on the rider today. Jane Doe and Mary Smith are here."),
    ]
    m = mapping(segs)
    hearing_text = " ".join(s.text for s in m.values())
    cases = {
        "Four witnesses said Entergy uses the GAJA rider.": None,
        "A Commission-approved tariff for Cypress Solar was discussed.": None,
        "Three witnesses opposed the rider.": "number_unsaid",
        "Walmart opposed the rider.": "name_unsaid",
        "Senator Hester asked about the rider.": "name_unsaid",
        "Jane Smith opposed the rider.": "name_unsaid",
    }
    for text, reason in cases.items():
        assert recaps.check_sentence(text, [m[5]], "", hearing_text) == reason, text


def test_recap_counts_and_scales_grounded_as_whole_values():
    m = mapping([seg(0, text="Twenty-nine witnesses signed up. We heard 25 witnesses. It costs $50 million "
                                 "over a four-year term. We took up 21 bills and Senate Bill 1,004.")])
    cases = {
        "Twenty-nine witnesses signed up.": None,
        "Twenty-five witnesses testified.": None,
        "Twenty-one bills were taken up.": None,
        "Senate Bill 1,004 was taken up.": None,
        "Nine witnesses signed up.": "number_unsaid",
        "The program costs $50 million.": None,
        "The program costs fifty million dollars.": None,
        "The program costs $50 billion.": "number_unsaid",
        "The program costs fifty billion dollars.": "number_unsaid",
        "The program costs $50.": "number_unsaid",
        "The program runs a three-year term.": "number_unsaid",
    }
    for text, reason in cases.items():
        assert recaps.check_sentence(text, [m[0]], "") == reason, text


def test_recap_number_words_read_whole():
    m = mapping([
        seg(0, text="Two hundred fifty witnesses came for a four-year term costing two million dollars, or $1,250K."),
        seg(1, text="We heard from 21 Pulaski County residents. The fee is $50"),
        seg(2, text="million over time."),
    ])
    cases = {
        "Two hundred fifty witnesses came.": None,
        "Fifty witnesses came.": "number_unsaid",
        "It costs two million dollars.": None,
        "It costs one million dollars.": "number_unsaid",
        "It runs a one-year term.": "number_unsaid",
        "It costs $250K.": "number_unsaid",
        "Fees rose .5%.": "number_unsaid",
    }
    for text, reason in cases.items():
        assert recaps.check_sentence(text, [m[0]], "") == reason, text
    assert recaps.check_sentence("Twenty-one Pulaski County residents spoke.", [m[1]], "") is None
    assert recaps.check_sentence("The fee is $50 million.", [m[1], m[2]], "") is None


def test_recap_honorific_name_grounded_as_a_whole():
    m = mapping([seg(0, text="Senator Jane Doe asked about the rule. Mary Smith answered.")])
    assert recaps.check_sentence("Senator Jane Doe asked about the rule.", [m[0]], "") is None
    assert recaps.check_sentence("Senator Jane Smith asked about the rule.", [m[0]], "") == "name_unsaid"
    initials = mapping([seg(0, text="Senator Jane R. Doe asked about the rule. Mary Smith answered.")])
    assert recaps.check_sentence("Senator Jane R. Smith asked.", [initials[0]], "") == "name_unsaid"
    assert recaps.check_sentence("Senator Jane R Smith asked.", [initials[0]], "") == "name_unsaid"
    assert recaps.check_sentence("Senator Jane R Doe asked.", [initials[0]], "") is None
    two = mapping([verified(0, "Mary Jane"), verified(1, "Smith Jones")])
    assert recaps.check_sentence("Jane Smith spoke.", [two[0], two[1]], "") == "name_unsaid"


def test_recap_ghost_citation_and_threshold():
    segs = recap_segs()
    parsed = {"sentences": [
        {"text": "The committee gave the bill a do pass recommendation.", "segs": [2]},
        {"text": "The meeting was called to order.", "segs": [99]},
        {"text": "No citation here.", "segs": []},
    ]}
    out, meta = recaps.gate_recap(mapping(segs), parsed, "")
    # One survivor of three: too little to show.
    assert out == [] and meta.kept == 1
    assert meta.drops == {"ghost_citation": 1, "citations": 1}


# ---------------------------------------------------------------- budget + hand-off


def test_week_start_is_monday_chicago():
    # Sunday 2026-11-01 23:30 Chicago (CST after the DST change) is still the week of Oct 26.
    ws = budget.week_start(datetime(2026, 11, 2, 5, 30, tzinfo=UTC))
    assert ws == datetime(2026, 10, 26, 5, 0, tzinfo=UTC)  # Monday 00:00 CDT
    ws = budget.week_start(datetime(2026, 11, 2, 6, 30, tzinfo=UTC))
    assert ws == datetime(2026, 11, 2, 6, 0, tzinfo=UTC)  # Monday 00:00 CST


def test_budget_state():
    st = budget.BudgetState(season="interim", limit_usd=2.0, spent_usd=1.7, week_start=datetime.now(UTC))
    assert st.status == "near"
    assert st.can_spend(0.3) and not st.can_spend(0.31)
    assert budget.BudgetState("session", 8.0, 8.0, datetime.now(UTC)).status == "exhausted"
    assert budget.BudgetState("session", 8.0, 1.0, datetime.now(UTC)).status == "ok"


def test_limit_for_season(monkeypatch):
    assert budget.limit_for(True) == ("session", 8.0)
    assert budget.limit_for(False) == ("interim", 2.0)
    assert budget.limit_for(None) == ("interim_fallback", 2.0)


def test_due_check_date():
    # 2026-10-26 10:00 Chicago: the due day is 10-24.
    assert handoff.due_check_date(datetime(2026, 10, 26, 15, 0, tzinfo=UTC)).isoformat() == "2026-10-24"


def test_recap_spoken_name_follows_the_same_speaker_only():
    intro = seg(6, label="Unidentified speaker D", text="Bishop with WorkEd Consulting.")
    later = seg(32, label=intro.label, police_name="Mason Bishop", text="We reviewed the program.")
    other = seg(14, label="Unidentified speaker B", text="Mason Bishop is here.")
    m = mapping([intro, other, later])
    proposal = {"sentences": [
        {"text": "Bishop presented the review.", "segs": [32]},
        {"text": "The committee heard from WorkEd Consulting.", "segs": [6]},
    ]}
    out, meta = recaps.gate_recap(m, proposal, "")
    assert len(out) == 2, meta.line()
    assert out[0]["citations"][0]["seg_idx"] == later.idx
    assert recaps.check_sentence("Bishop spoke.", [later], "", all_segs=m) is None
    # Neither the hidden first name nor an unrelated introduction is evidence.
    assert recaps.check_sentence("Mason Bishop spoke.", [later], "", other.text, m) == "unverified_speaker_named"
    intro.label = other.label
    assert recaps.check_sentence("Bishop spoke.", [later], "", other.text, m) == "unverified_speaker_named"
    intro.label = later.label = "Unidentified speaker"
    assert recaps.check_sentence("Bishop spoke.", [later], "", all_segs=m) == "unverified_speaker_named"


def test_recap_lowercase_common_words_are_not_speaker_names():
    turn = seg(1, police_name="Bill May")
    assert recaps.check_sentence("The bill may pass.", [turn], "") is None
    for text in ("Bill spoke.", "A member asked May.", "The bill may pass, May said."):
        assert recaps.check_sentence(text, [turn], "") == "unverified_speaker_named"


def test_recap_chair_recognition_only_grounds_names():
    chair = seg(4, label="Chair", text="Representative Beck, you're recognized on HB 702 for 15 minutes.")
    turn = seg(5, police_name="Rick Beck", text="Thank you for the time.")
    m = mapping([chair, turn])
    assert recaps.check_sentence("Rep. Beck spoke.", [turn], "", all_segs=m) is None
    assert recaps.check_sentence("Representative Beck spoke.", [turn], "", all_segs=m) is None
    assert recaps.check_sentence("Senator Beck spoke.", [turn], "", all_segs=m) == "name_unsaid"
    assert recaps.check_sentence("Representative Beck discussed HB 702.", [turn], "", all_segs=m) == "bill_unsaid"
    assert recaps.check_sentence("Beck spoke for 15 minutes.", [turn], "", all_segs=m) == "number_unsaid"
    later = seg(7)
    m[7] = later
    assert recaps.check_sentence("Representative Beck spoke.", [later], "", chair.text, m) == "name_unsaid"
    turn.text = "I'm Representative Beck."
    assert recaps.check_sentence("Representative Beck spoke.", [later], "", all_segs=m) is None
    assert recaps.check_sentence("Representative Jane Beck spoke.", [later], "", all_segs=m) == "name_unsaid"


@pytest.mark.parametrize("size", [9, 16, 24])
def test_recap_validates_all_citations_before_sampling(size):
    m = mapping([seg(i, text="We reviewed the bill.") for i in range(size)])
    evenly = [round(i * (size - 1) / 7) for i in range(8)]
    ev_num = next(i for i in m if i not in evenly)
    m[ev_num].text = "House Bill 702."
    parsed = {"sentences": [
        {"text": "The committee reviewed HB 702.", "segs": list(reversed(m))},
        {"text": "The bill came up for review.", "segs": [1, 0, 1]},
    ]}
    out, meta = recaps.gate_recap(m, parsed, "")
    assert len(out) == 2, meta.line()
    stored_idxs = [c["seg_idx"] for c in out[0]["citations"]]
    assert len(stored_idxs) == 8
    assert ev_num + 100 in stored_idxs  # evidence segment MUST stay in stored chips
    assert stored_idxs[0] == 100 and stored_idxs[-1] == (size - 1) + 100
    by_idx = {s.idx: s for s in m.values()}
    stored_segs = [by_idx[i] for i in stored_idxs]
    assert recaps.check_sentence(out[0]["text"], stored_segs, "", all_segs=m) is None
    assert [c["seg_idx"] for c in out[1]["citations"]] == [100, 101]


def test_recap_rejects_invalid_citation_lists_and_ghosts_beyond_eight():
    bad = [[], None, "0", list(range(25)), [*range(9), 99], [False]]
    _, meta = recaps.gate_recap(mapping([seg(i) for i in range(25)]), {
        "sentences": [{"text": "The bill passed.", "segs": cites} for cites in bad],
    }, "")
    assert meta.drops == {"citations": 4, "ghost_citation": 2}


@pytest.mark.parametrize(("kept", "total", "accepted"), [
    (1, 1, False), (2, 2, True), (2, 3, False), (4, 5, True),
    (4, 8, False), (5, 8, False), (6, 8, True),
])
def test_recap_requires_three_quarters(kept, total, accepted):
    parsed = {"sentences": [
        {"text": "The bill passed.", "segs": [0] if i < kept else []} for i in range(total)
    ]}
    out, meta = recaps.gate_recap(mapping([seg(0)]), parsed, "")
    assert bool(out) is accepted
    assert (meta.kept, meta.proposed) == (kept, total)
    assert len(meta.survivors) == kept


def chapters_at(count, spacing=300):
    return [SimpleNamespace(offset_s=i * spacing, label=f"Agency {i}", bill=None) for i in range(count)]


@pytest.mark.parametrize(("minutes", "count", "tier", "low", "high", "cap"), [
    (None, 0, "short", 3, 5, 6), (19, 6, "short", 3, 5, 6),
    (20, 1, "standard", 6, 9, 10), (5, 7, "standard", 6, 9, 10),
    (74, 14, "standard", 6, 9, 10), (75, 0, "long", 10, 13, 14),
    (75, 2, "standard", 6, 9, 10), (10, 15, "long", 10, 13, 14),
    (179, 24, "long", 10, 13, 14), (180, 0, "marathon", 14, 17, 18),
    (180, 4, "standard", 6, 9, 10), (None, 25, "marathon", 14, 17, 18),
])
def test_recap_tier_and_instruction(minutes, count, tier, low, high, cap):
    chapters = chapters_at(count)
    chapters.extend(SimpleNamespace(label=label, offset_s=0) for label in [
        "Call to order", "Invocation", "Prayer and roll call", "Approval of the minutes",
        "Housekeeping", "Announcements", "Closing remarks & adjournment", "Recess",
    ])
    limits = recaps.recap_budget(minutes * 60_000 if minutes else None, chapters)
    assert limits == recaps.RecapBudget(tier, low, high, cap, count)
    prompt = recaps.recap_instruction(limits, chapters)
    assert f"{low} to {high} sentences" in prompt and f"Never exceed {cap}" in prompt
    assert "1 to 8 segment numbers" in prompt and "chronological" in prompt
    assert ("Bundle uncontested" in prompt) == (tier in ("long", "marathon") or count >= 10)
    assert "AGENDA OUTLINE" in prompt


def test_recap_custom_and_default_sentence_caps():
    parsed = {"sentences": [{"text": "The bill passed.", "segs": [0]}] * 18}
    m = mapping([seg(0)])
    # Over-cap limit drops must not count against the 75% grounding survival bar.
    out, meta = recaps.gate_recap(m, parsed, "")
    assert len(out) == 8 and meta.kept == 8 and meta.drops == {"limit": 10}
    out, meta = recaps.gate_recap(m, parsed, "", max_sentences=18)
    assert len(out) == meta.kept == 18


def cited_minutes(*minutes):
    return [{"citations": [{"start_ms": m * 60_000, "end_ms": (m + 1) * 60_000} for m in minutes]}]


def test_recap_uncovered_tail_counts_time_only_in_substantive_chapters():
    find = recaps.find_coverage_gaps
    chapters = chapters_at(4)
    first = cited_minutes(0, 9)
    assert find(first, chapters, 20 * 60_000) == ["10:00 Agency 2 / 15:00 Agency 3"]
    assert not find(first, chapters, 20 * 60_000 - 1)
    assert not find(first, chapters, None)
    assert not find([], chapters[:3], 60 * 60_000)
    assert not find(cited_minutes(0, 10), chapters, 40 * 60_000)  # Only 25% trailing.
    # A real overlap across the boundary covers both chapters.
    first[0]["citations"][-1]["end_ms"] += 1
    assert not find(first, chapters, 20 * 60_000)
    chapters.append(SimpleNamespace(label="Adjournment", offset_s=19 * 60))
    assert not find(cited_minutes(0, 9), chapters, 60 * 60_000)
    chapters[-1].offset_s = 20 * 60
    assert find(cited_minutes(0, 9), chapters, None)


def test_recap_coverage_contiguous_blocks_and_fraction_boundaries():
    find = recaps.find_coverage_gaps
    for count, expected in [(5, False), (6, True), (16, True), (17, False)]:
        gaps = find(cited_minutes(*range(4, count)), chapters_at(count, 60), count * 60_000)
        assert bool(gaps) is expected
    assert not find(cited_minutes(0, 4, 7), chapters_at(8, 60), None)
    gaps = find(cited_minutes(0, 5), chapters_at(10), 50 * 60_000)
    # The trailing run also satisfies the block rule. Report it only once.
    assert len(gaps) == 1 and "Agency 2" in gaps[0] and "Agency 9" in gaps[0]
    gaps = find(cited_minutes(0, 25), chapters_at(10), 50 * 60_000)
    assert len(gaps) == 2 and "Agency 1" in gaps[0] and "Agency 9" in gaps[1]


@pytest.fixture
def recap_sweep(monkeypatch):
    """Exercise process_hearing and the real _call with an in-memory ledger and model."""
    hearing = SimpleNamespace(id=uuid.uuid4(), title="Audit", date=datetime.now(UTC).date(),
                              duration_ms=20 * 60_000, post_processing_flags={})
    segments = mapping([
        seg(i, text="The committee reviewed the report.", police_name="Paula Stone",
            start_ms=i * 300_000, end_ms=i * 300_000 + 300_000)
        for i in range(4)
    ])
    pt = PromptTranscript(hearing.id, hearing.title, segments, "Public transcript prefix")
    db = Mock()
    db.execute = AsyncMock()
    db.execute.return_value = Mock()
    db.execute.return_value.scalar.return_value = False
    db.execute.return_value.scalars.side_effect = [chapters_at(4), []]

    @asynccontextmanager
    async def session():
        yield db

    state = budget.BudgetState("interim", 2, 0, datetime.now(UTC))
    monkeypatch.setattr(sweep, "get_settings", lambda: SimpleNamespace(
        recaps_backfill_days=30, ai_content_recent_days=14, moments_core_mode="off",
        recaps_model="anthropic/claude-sonnet-5.5",
    ))
    monkeypatch.setattr(sweep, "session_scope", session)
    monkeypatch.setattr(sweep, "load_prompt_transcript", AsyncMock(return_value=pt))
    monkeypatch.setattr(sweep, "set_status", AsyncMock())
    monkeypatch.setattr(sweep.recap_notify, "notify_recap_ready", AsyncMock())
    monkeypatch.setattr(budget, "load_state", AsyncMock(return_value=state))
    monkeypatch.setattr(budget, "record", AsyncMock())
    complete = AsyncMock()
    result = sweep.SweepResult()

    async def run(*drafts):
        complete.side_effect = [
            Completion(text=d if isinstance(d, str) else json.dumps({"sentences": d}),
                       model=f"pass-{i}", cost_usd=0.01, prompt_tokens=500, completion_tokens=150)
            for i, d in enumerate(drafts, 1)
        ]
        await sweep.process_hearing(hearing, complete, result)
        assert result.failed == 0
        return sweep.set_status.await_args

    return SimpleNamespace(run=run, db=db, result=result, complete=complete, pt=pt, hearing=hearing)


def report(i):
    return {"text": "The committee reviewed the report.", "segs": [i]}


async def test_recap_sweep_repairs_rejections_once_with_cached_prefix(recap_sweep):
    run = recap_sweep
    first = [report(0), report(1), {"text": "The report cost $99.", "segs": [1]},
             {"text": "Paula Stone presented the report.", "segs": [1]}]
    status = await run.run(first, [report(i) for i in range(4)])
    assert run.result.recaps_stored == 1 and run.result.spent_usd == 0.02
    assert status.args[-2:] == ("recap", "stored")
    assert status.kwargs == dict(gate="4/4 kept", prompt="recap-3", tier="standard",
                                 repaired=True, repair_attempted=True, coverage_gaps=0, chapters=4)
    assert [c.kwargs["task"] for c in budget.record.await_args_list] == ["recap", "recap_repair"]
    assert budget.load_state.await_count == 2
    initial, repair = run.complete.await_args_list
    assert initial.args[1] == repair.args[1] == run.pt.text
    assert initial.args[3] == repair.args[3] == 6000
    prompt = repair.args[2]
    assert '"segs": [1]' in prompt and '"segs": [101]' not in prompt
    assert report(0)["text"] in prompt and "The report cost $99." in prompt
    assert "do not say this number" in prompt and "presented the report." in prompt
    assert "10:00 Agency 2 / 15:00 Agency 3" in prompt
    assert all(word not in prompt for word in ("Paula", "Stone", "police_name"))
    stored = run.db.add.call_args.args[0]
    assert stored.model == "pass-2" and stored.dropped == 0
    sweep.recap_notify.notify_recap_ready.assert_awaited_once_with(run.hearing, stored.sentences, [None] * 4)


async def test_recap_sweep_gap_alone_triggers_repair_and_prefers_coverage(recap_sweep):
    status = await recap_sweep.run([report(0), report(1)], [report(0), report(3)])
    assert status.kwargs["repaired"] and status.kwargs["coverage_gaps"] == 0
    assert recap_sweep.db.add.call_args.args[0].sentences[-1]["citations"][0]["seg_idx"] == 103


@pytest.mark.parametrize("second", ["invalid", [report(0)], [report(0), report(1), report(1)]])
async def test_recap_sweep_falls_back_to_valid_first_pass(recap_sweep, second):
    first = [report(0), report(1), report(3), {"text": "The report cost $99.", "segs": [1]}]
    status = await recap_sweep.run(first, second)
    assert recap_sweep.complete.await_count == 2
    assert not status.kwargs["repaired"] and status.kwargs["gate"] == "3/4 kept (number_unsaid=1)"
    stored = recap_sweep.db.add.call_args.args[0]
    assert stored.model == "pass-1" and stored.dropped == 1


async def test_recap_sweep_no_invalid_fallback_or_third_call(recap_sweep):
    first = [report(0), report(1), {"text": "The report cost $99.", "segs": [1]}]
    status = await recap_sweep.run(first, first)
    assert recap_sweep.complete.await_count == 2
    assert status.args[-1] == "gated_out" and status.kwargs["coverage_gaps"] == 1
    recap_sweep.db.add.assert_not_called()
    sweep.recap_notify.notify_recap_ready.assert_not_awaited()


@pytest.mark.parametrize("malformed", ["invalid", '{"sentences": "invalid"}'])
async def test_recap_sweep_unparseable_first_pass_repaired(recap_sweep, malformed):
    recap_sweep.db.execute.return_value.scalars.side_effect = [[], []]
    status = await recap_sweep.run(malformed, [report(0), report(3)])
    assert status.args[-1] == "stored" and status.kwargs["repaired"]


async def test_recap_sweep_clean_marathon_uses_full_budget_once(recap_sweep):
    recap_sweep.hearing.duration_ms = 180 * 60_000
    recap_sweep.db.execute.return_value.scalars.side_effect = [[], []]
    status = await recap_sweep.run([report(i % 4) for i in range(17)])
    assert status.kwargs["tier"] == "marathon" and not status.kwargs["repaired"]
    assert status.kwargs["gate"] == "17/17 kept"
    assert recap_sweep.complete.await_count == 1


async def test_recap_sweep_stops_before_over_budget_repair(recap_sweep):
    budget.load_state.side_effect = [
        budget.BudgetState("interim", 2, spent, datetime.now(UTC)) for spent in (0, 2)
    ]
    # Valid paid-for first draft must be stored before raising BudgetStopError.
    with pytest.raises(sweep.BudgetStopError):
        await recap_sweep.run([report(0), report(1)])
    assert recap_sweep.complete.await_count == budget.record.await_count == 1
    assert recap_sweep.db.add.call_count == 1
    assert sweep.set_status.await_args.args[-1] == "stored"
    assert sweep.set_status.await_args.kwargs["repair_attempted"] is True


async def test_recap_sweep_prefers_more_survivors_at_equal_coverage(recap_sweep):
    first = [report(0), report(1), report(3), {"text": "The report cost $99.", "segs": [1]}]
    status = await recap_sweep.run(first, [report(i) for i in range(4)])
    assert status.kwargs["repaired"] and status.kwargs["gate"] == "4/4 kept"


def test_recap_tail_fraction_inclusive_and_mixed_agenda():
    chapters = chapters_at(10)
    chapters[-1].label = "Closing remarks and audit findings"
    assert recaps.recap_budget(None, chapters).substantive_chapters == 10
    assert recaps.find_coverage_gaps(cited_minutes(*range(0, 35, 5)), chapters, 50 * 60_000)
    assert not recaps.find_coverage_gaps(cited_minutes(*range(0, 40, 5)), chapters, 50 * 60_000)



def test_recap_critic_blocks_chair_pool_mention_and_thank_you():
    # Attack 1: Chair recognized Senator Hill earlier; citing only Chair's vote turn must fail.
    chair_rec = seg(0, label="Unidentified speaker A", text="Senator Hill, you're recognized.")
    hill_turn = seg(1, label="Unidentified speaker B", text="Thank you, I support this.")
    jones_turn = seg(2, label="Unidentified speaker C", text="I move do pass.")
    chair_vote = seg(3, label="Unidentified speaker A", text="Motion for do pass carries.")
    m = mapping([chair_rec, hill_turn, jones_turn, chair_vote])
    assert recaps.check_sentence("Senator Hill moved do pass and the motion carried.", [chair_vote], "", all_segs=m) == "name_unsaid"

    # Attack 2: "I'm here with Dr. Patel" is a mention, not a self-introduction.
    d_intro = seg(10, label="Unidentified speaker D", text="I'm Cameron Christie, I'm here with Dr. Patel.")
    d_later = seg(12, label="Unidentified speaker D", text="We recommend approval of the rule.")
    m2 = mapping([d_intro, d_later])
    assert recaps.check_sentence("Dr. Patel recommended approval of the rule.", [d_later], "", all_segs=m2) == "name_unsaid"

    # Attack 3: Closing "Thank you, Representative Beck" must NOT ground the NEXT speaker.
    close_thanks = seg(20, label="Unidentified speaker A", text="Thank you, Representative Beck.")
    next_speaker = seg(21, label="Unidentified speaker F", text="I oppose the bill.")
    m3 = mapping([close_thanks, next_speaker])
    assert recaps.check_sentence("Representative Beck opposed the bill.", [next_speaker], "", all_segs=m3) == "name_unsaid"

    # Positive: chair recognition at end of previous segment grounds next turn AND adds receipt chip.
    rec_seg = seg(30, label="Unidentified speaker A", text="Do we have any questions? Representative Beck.")
    beck_seg = seg(31, label="Unidentified speaker E", police_name="Rick Beck", text="How many counties have centers?")
    m4 = mapping([rec_seg, beck_seg])
    out, meta = recaps.gate_recap(m4, {"sentences": [
        {"text": "Representative Beck asked how many counties have centers.", "segs": [31]},
        {"text": "Members asked questions about centers.", "segs": [30, 31]},
    ]}, "")
    assert len(out) == 2, meta.line()
    assert [c["seg_idx"] for c in out[0]["citations"]] == [130, 131]


def test_recap_critic_procedural_variants_and_edge_chapters():
    labels = [
        "Meeting adjourned",
        "Approval of Minutes from March 3",
        "Recess until 1:30",
        "Opening remarks by the chair",
        "Closing remarks and adjournment",
    ]
    chs = [SimpleNamespace(offset_s=i * 60, label=lbl, bill=None) for i, lbl in enumerate(labels)]
    assert recaps.recap_budget(15 * 60_000, chs).substantive_chapters == 0
    zero_chs = [SimpleNamespace(offset_s=0, label=f"Agency {i}", bill=None) for i in range(6)]
    none_chs = [SimpleNamespace(offset_s=None, label=f"Agency {i}", bill=None) for i in range(6)]
    assert recaps.find_coverage_gaps([], zero_chs, 60 * 60_000) == []
    assert recaps.find_coverage_gaps([], none_chs, 60 * 60_000) == []


def test_recap_critic_repair_redaction_preserves_lowercase_words():
    s0 = seg(0, police_name="Grant Hill", text="We approved a grant of $5 million.")
    m = mapping([s0])
    _, meta = recaps.gate_recap(m, {"sentences": [
        {"text": "Grant approved a grant of $99 million.", "segs": [0]},
    ]}, "")
    prompt = recaps.repair_instruction(recaps.recap_budget(10 * 60_000, []), [], meta, [], m)
    assert "[name] approved a grant of $99 million." in prompt


async def test_recap_critic_skips_repair_on_9_of_10_clean_coverage(recap_sweep):
    recap_sweep.hearing.duration_ms = 60 * 60_000
    first = [report(i % 4) for i in range(9)] + [{"text": "The report cost $99.", "segs": [1]}]
    status = await recap_sweep.run(first)
    assert recap_sweep.complete.await_count == 1
    assert status.args[-1] == "stored" and not status.kwargs["repair_attempted"]


async def test_recap_critic_parsed_gated_first_plus_unparseable_repair_is_gated_out(recap_sweep):
    first = [report(0), report(1), {"text": "The report cost $99.", "segs": [1]}]
    status = await recap_sweep.run(first, "not valid json")
    assert recap_sweep.complete.await_count == 2
    assert status.args[-1] == "gated_out" and status.kwargs["repair_attempted"] is True


async def test_recap_critic_thin_repair_cannot_replace_rich_first_draft(recap_sweep):
    first = [report(0), report(1), report(0), report(1), report(0), report(1)]
    thin_repair = [report(0), report(3)]
    status = await recap_sweep.run(first, thin_repair)
    assert status.args[-1] == "stored"
    assert not status.kwargs["repaired"]
    assert status.kwargs["gate"] == "6/6 kept"



def test_recap_real_asr_shorthand_years_titles_and_saint():
    m = mapping([
        seg(0, text="The plan runs January 1, '27 through June 30, '27 in Saint Francis County."),
        seg(1, text="Jimmy Harris spoke for the department on the deductible."),
    ])
    assert recaps.check_sentence(
        "The plan runs January 1 through June 30, 2027 in St. Francis County.", [m[0]], "", all_segs=m
    ) is None
    assert recaps.check_sentence(
        "The plan runs through 2028 in St. Francis County.", [m[0]], "", all_segs=m
    ) == "number_unsaid"
    assert recaps.check_sentence(
        "Insurance Commissioner Jimmy Harris spoke on the deductible.", [m[1]], "", all_segs=m
    ) is None


def test_corroboration_and_short_turn_title_boundary():
    title = "Missy Irvin asks about costs"
    def check(good, bad):
        segments = [seg(0, verified_name="Missy Irvin", source_method="verified_auto", end_ms=good),
                    seg(1, police_name="Missy Irvin", end_ms=20000 + bad)]
        assert moments._identity_passes(segments[:1])
        assert not moments._identity_passes(segments)
        return moments.police_title_names(title, segments, "")
    assert check(8000, 2000) == title
    assert check(7999, 2000) is None
    assert check(30000, 3000) is None


def test_published_verification_sources_and_prompt():
    from types import SimpleNamespace

    from legtrack_media.ai_content.transcript import fold_segments
    from legtrack_media.speakers.published import SpeakerNamer

    lid = uuid.uuid4()
    namer = SpeakerNamer({"bulk"}, {lid: "Missy Irvin"}, {})
    assert namer(lid, None, "manual", "bulk") is None
    assert namer(lid, None, "manual", "A").verification_source == "human"
    assert namer(lid, None, "verified_auto", "A").verification_source == "corroborated"
    assert not namer(lid, None, "speaker_v2", "A").verified
    row = SimpleNamespace(idx=1, legislator_id=lid, external_speaker_id=None, diarization_label="A",
                          source_method="verified_auto", text="I move.", start_ms=0, end_ms=5000)
    assert fold_segments([row], namer).segments[0].source_method == "verified_auto"
