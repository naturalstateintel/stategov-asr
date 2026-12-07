"""Core AI content gates (specs/core-ai-content.md, specs/clip-feed.md).

The moments cases port stategov-app's gate.test.ts. One deliberate change:
the legacy gate named a speaker above a 0.85 confidence bar; the core reads
the public transcript and names only verified (person-confirmed) speakers.
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

from legtrack_media.ai_content import budget, handoff, moments, recaps
from legtrack_media.ai_content.transcript import PromptSegment, fold_segments, unidentified_label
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
