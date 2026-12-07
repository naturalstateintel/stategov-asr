"""Committee votes and motion outcomes (B-08): the grounding gate, the
heuristic parser and the model pass.

The gate never trusts the candidate: citations must point at real segments,
the bill and motion must be said in the cited text, start_ms comes from the
earliest cited segment, hearing/committee/date come from the caller, named
nays must be verified speakers or said verbatim, and an outcome, vote type or
tally the cited text does not say is cleared.
"""
from __future__ import annotations

import json
import uuid

from legtrack_media.ai_content import committee_actions as ca
from legtrack_media.ai_content.llm import Completion
from legtrack_media.ai_content.transcript import PromptSegment, PromptTranscript

F123_KEYS = {
    "hearing_id", "bill_id", "committee_name", "date", "motion_type", "outcome",
    "vote_type", "yeas", "nays", "named_nays", "start_ms", "cited_segs",
}

TEXTS = [
    "Members, next up is House Bill 1001 by Representative Jane Doe.",  # 0
    "Thank you, Mr. Chair. I would appreciate a good do pass.",  # 1
    "Senator Smith moves do pass. Is there a second? Second.",  # 2
    "Call the roll. The vote is 8 to 2. Let the record reflect Rep. Bob Jones voted no. Motion carries.",  # 3
    "HB1002 is next. The sponsor has asked that the bill be deferred. The bill is deferred.",  # 4
    "SB 12, Senator Roe. Move do pass as amended. All in favor say aye. Opposed. You have a do pass as amended.",  # 5
    "House Bill 1003. Motion for do not pass. All in favor. The motion fails.",  # 6
    "Next, testimony on SB 40 from the department about funding from 5 to 10 years.",  # 7
]


def segs(texts: list[str] = TEXTS, **verified: str) -> dict[int, PromptSegment]:
    out = {}
    for i, t in enumerate(texts):
        name = verified.get(str(i))
        out[i] = PromptSegment(
            num=i, idx=500 + i, start_ms=60_000 + i * 15_000, end_ms=60_000 + i * 15_000 + 14_000,
            text=t, label=name or "Unidentified speaker A", verified_name=name,
        )
    return out


def cand(**over) -> dict:
    c = {
        "bill_id": "HB1001", "motion_type": "do_pass", "outcome": "passed", "vote_type": "roll_call",
        "yeas": 8, "nays": 2, "named_nays": [], "cited_segs": [0, 2, 3], "start_ms": 1,
    }
    c.update(over)
    return c


def gate(items, s=None, allowed=None, **kw):
    meta = ca.ActionMeta()
    out = ca.validate_committee_actions(items, s or segs(), allowed or [], meta=meta, **kw)
    return out, meta


# ---------------------------------------------------------------------------
# Grounding gate
# ---------------------------------------------------------------------------


def test_gate_keeps_grounded_action_in_f123_shape() -> None:
    hid = uuid.uuid4()
    out, meta = gate([cand()], hearing_id=hid, committee_name="House Revenue & Taxation",
                     hearing_date="2026-05-06")
    assert meta.kept == 1
    assert out == [{
        "hearing_id": str(hid), "bill_id": "HB1001", "committee_name": "House Revenue & Taxation",
        "date": "2026-05-06", "motion_type": "do_pass", "outcome": "passed", "vote_type": "roll_call",
        "yeas": 8, "nays": 2, "named_nays": [], "start_ms": 60_000, "cited_segs": [500, 502, 503],
    }]
    assert set(out[0]) == F123_KEYS


def test_gate_rejects_uncited_actions() -> None:
    out, meta = gate([
        cand(cited_segs=[]),
        cand(cited_segs=None),
        {k: v for k, v in cand().items() if k != "cited_segs"},
        cand(cited_segs=[99]),  # not in the transcript
        cand(cited_segs=[0, "3"]),
        cand(cited_segs=[True]),
        cand(cited_segs=list(range(8)) * 2),  # over the cap
    ])
    assert out == []
    assert meta.drops == {"citations": 7}


def test_gate_rejects_bill_or_motion_not_said_in_cited_text() -> None:
    out, meta = gate([
        cand(cited_segs=[2, 3]),  # bill named only in segment 0
        cand(bill_id="HB1009"),
        cand(bill_id="nonsense"),
        cand(motion_type="table"),  # nobody said table
        cand(motion_type="filibuster"),
    ])
    assert out == []
    assert meta.drops == {"bill_unsaid": 2, "bill_missing": 1, "motion_unsaid": 1, "motion_type": 1}


def test_gate_derives_start_ms_from_earliest_cited_segment() -> None:
    out, _ = gate([cand(start_ms=999_999_999, cited_segs=[3, 0, 2])])
    assert out[0]["start_ms"] == 60_000
    assert out[0]["cited_segs"] == [500, 502, 503]
    out, _ = gate([cand(bill_id="SB12", motion_type="do_pass_as_amended", vote_type="voice",
                        yeas=None, nays=None, cited_segs=[5], start_ms=0)])
    assert out[0]["start_ms"] == 60_000 + 5 * 15_000


def test_gate_ignores_candidate_hearing_committee_and_date() -> None:
    out, _ = gate([cand(hearing_id="fake", committee_name="Made Up Committee", date="1999-01-01")])
    assert out[0]["hearing_id"] is None
    assert out[0]["committee_name"] is None
    assert out[0]["date"] is None


def test_gate_filters_hallucinated_named_nays() -> None:
    out, meta = gate([cand(named_nays=[
        "Rep. Bob Jones",  # said verbatim in segment 3
        "Bob Jones",  # same person, deduped
        "Rep. Jane Doe",  # verified speaker
        "Sen. Fabricated Person",  # never said, not verified
        "Unidentified speaker A",
        "Rep. Jones; DROP TABLE",
        42,
    ])], allowed=["Jane Doe"])
    assert out[0]["named_nays"] == ["Rep. Bob Jones", "Rep. Jane Doe"]
    assert meta.names_dropped == 4


def test_gate_named_nays_from_verified_segment_label() -> None:
    s = segs(**{"3": "Tom Verified"})
    out, _ = gate([cand(named_nays=["Rep. Tom Verified", "Rep. Verified"])], s=s)
    assert out[0]["named_nays"] == ["Rep. Tom Verified"]


def test_gate_named_nays_cleared_when_more_than_nays() -> None:
    out, _ = gate([cand(nays=0, yeas=None, named_nays=["Rep. Bob Jones"])])
    # 0 nays is not a tally said aloud, so counts clear; names stay grounded.
    assert out[0]["yeas"] is None and out[0]["nays"] is None
    s = segs([*TEXTS[:3], "Call the roll. The vote is 9 to 0. Rep. Bob Jones voted no. Motion carries."])
    out, _ = gate([cand(yeas=9, nays=0, named_nays=["Rep. Bob Jones"])], s=s)
    assert out[0]["nays"] == 0
    assert out[0]["named_nays"] == []


def test_gate_drops_ungrounded_or_invalid_counts() -> None:
    for over in ({"yeas": 9, "nays": 1}, {"yeas": -8, "nays": 2}, {"yeas": 8.5, "nays": 2},
                 {"yeas": True, "nays": 2}, {"yeas": 800, "nays": 2}):
        out, _ = gate([cand(**over)])
        assert (out[0]["yeas"], out[0]["nays"]) == (None, None), over
    out, _ = gate([cand(yeas="8", nays="2")])
    assert (out[0]["yeas"], out[0]["nays"]) == (8, 2)
    # Half a tally is completed from the tally said aloud.
    out, _ = gate([cand(yeas=8, nays=None)])
    assert (out[0]["yeas"], out[0]["nays"]) == (8, 2)


def test_gate_normalizes_enums_and_clears_ungrounded_outcome_and_vote_type() -> None:
    out, _ = gate([cand(motion_type="Do Pass", outcome="Carried", vote_type="Roll Call")])
    assert (out[0]["motion_type"], out[0]["outcome"], out[0]["vote_type"]) == ("do_pass", "passed", "roll_call")
    # Segment 4 says deferred but no vote: "passed" is not said, "voice" is not said.
    out, _ = gate([cand(bill_id="HB1002", motion_type="defer", outcome="passed", vote_type="voice",
                        yeas=None, nays=None, cited_segs=[4])])
    assert out[0]["outcome"] == "other"
    assert out[0]["vote_type"] is None
    out, _ = gate([cand(bill_id="HB1002", motion_type="deferred", outcome="deferred", vote_type=None,
                        yeas=None, nays=None, cited_segs=[4])])
    assert (out[0]["motion_type"], out[0]["outcome"]) == ("defer", "deferred")
    out, _ = gate([cand(outcome="weird")])
    assert out[0]["outcome"] == "other"


def test_gate_unanimous_with_nays_is_cleared() -> None:
    s = segs([*TEXTS[:3], "Without objection the motion carries. The vote is 8 to 2."])
    out, _ = gate([cand(vote_type="unanimous")], s=s)
    assert out[0]["vote_type"] is None


def test_gate_dedupes_and_accepts_wrapped_object() -> None:
    out, meta = gate({"actions": [cand(), cand(), "junk"]})
    assert len(out) == 1
    assert meta.drops == {"duplicate": 1, "malformed": 1}
    assert gate(None)[0] == []
    assert gate({"actions": "nope"})[0] == []


def test_gate_accepts_plain_segment_dicts() -> None:
    plain = [{"idx": 7 + i, "start_ms": 1000 * i, "text": t} for i, t in enumerate(TEXTS[:4])]
    out = ca.validate_committee_actions([cand(cited_segs=[7, 9, 10])], plain, [])
    assert out[0]["cited_segs"] == [7, 9, 10]
    assert out[0]["start_ms"] == 0


# ---------------------------------------------------------------------------
# Heuristic parser
# ---------------------------------------------------------------------------


def test_tallies_said() -> None:
    assert ca.tallies_said("eight ayes, two nays") == {(8, 2)}
    assert ca.tallies_said("The vote is 7-3.") == {(7, 3)}
    assert ca.tallies_said("motion carried 11 to 0") == {(11, 0)}
    assert ca.tallies_said("a 6 to 4 vote") == {(6, 4)}
    assert ca.tallies_said("5 yeas and 3 nays") == {(5, 3)}
    assert ca.tallies_said("10 in favor, 1 opposed") == {(10, 1)}
    assert ca.tallies_said("from 5 to 10 years") == set()
    assert ca.tallies_said("under section 26-51-101") == set()


def test_heuristic_parses_clear_motions_without_a_model() -> None:
    hid = uuid.uuid4()
    out = ca.heuristic_committee_actions(segs(), [], hearing_id=hid,
                                         committee_name="House Revenue & Taxation", hearing_date="2026-05-06")
    got = [(a["bill_id"], a["motion_type"], a["outcome"], a["vote_type"], a["yeas"], a["nays"]) for a in out]
    assert got == [
        ("HB1001", "do_pass", "passed", "roll_call", 8, 2),
        ("HB1002", "defer", "deferred", None, None, None),
        ("SB12", "do_pass_as_amended", "passed", "voice", None, None),
        ("HB1003", "do_not_pass", "failed", "voice", None, None),
    ]
    first = out[0]
    assert first["named_nays"] == ["Rep. Bob Jones"]
    assert first["cited_segs"] == [500, 502, 503]
    assert first["start_ms"] == 60_000
    assert all(set(a) == F123_KEYS and a["hearing_id"] == str(hid) for a in out)
    # The presenter asking for a do pass (segment 1) is not cited as a motion.
    assert 501 not in first["cited_segs"]


def test_heuristic_ignores_ask_without_motion_or_outcome() -> None:
    texts = ["House Bill 1001 is before us.", "I respectfully ask for a do pass.", "Any questions? None."]
    assert ca.heuristic_committee_actions(segs(texts)) == []


def test_heuristic_needs_an_outcome() -> None:
    texts = ["House Bill 1001.", "Move do pass.", "Second.", "Questions on the motion?"]
    assert ca.heuristic_committee_actions(segs(texts)) == []


def test_heuristic_without_bill_emits_nothing() -> None:
    texts = ["Move do pass.", "All in favor. Motion carries."]
    assert ca.heuristic_committee_actions(segs(texts)) == []


def test_heuristic_unanimous_and_withdraw() -> None:
    texts = [
        "Senate Bill 7. Motion to do pass. Hearing no objection, the motion carries.",
        "House Bill 22. Mr. Chair, I'd like to withdraw the bill at this time.",
    ]
    out = ca.heuristic_committee_actions(segs(texts))
    assert [(a["bill_id"], a["motion_type"], a["outcome"], a["vote_type"]) for a in out] == [
        ("SB7", "do_pass", "passed", "unanimous"),
        ("HB22", "withdraw", "withdrawn", None),
    ]


# ---------------------------------------------------------------------------
# Model pass
# ---------------------------------------------------------------------------


async def test_extract_committee_actions_gates_model_output() -> None:
    s = segs()
    hid = uuid.uuid4()
    pt = PromptTranscript(hearing_id=hid, title="House Revenue", segments=s, text="numbered transcript")
    reply = {"actions": [
        cand(start_ms=5, named_nays=["Rep. Bob Jones", "Sen. Invented Name"]),
        cand(bill_id="HB4444", cited_segs=[0]),  # bill never said
        cand(cited_segs=[77]),  # ghost citation
    ]}
    calls = []

    async def complete(model, transcript, instruction, max_tokens):
        calls.append((model, transcript, instruction, max_tokens))
        return Completion(text="```json\n" + json.dumps(reply) + "\n```", model=model, cost_usd=0.01,
                          prompt_tokens=10, completion_tokens=10)

    meta = ca.ActionMeta()
    out, completion = await ca.extract_committee_actions(
        complete, "anthropic/claude-haiku-5.5", pt, committee_name="House Revenue & Taxation", meta=meta
    )
    assert calls[0][1] == "numbered transcript"
    assert calls[0][2] == ca.COMMITTEE_ACTIONS_JSON_INSTRUCTION
    assert completion.cost_usd == 0.01
    assert len(out) == 1
    assert out[0]["hearing_id"] == str(hid)
    assert out[0]["start_ms"] == 60_000
    assert out[0]["named_nays"] == ["Rep. Bob Jones"]
    assert meta.proposed == 3 and meta.kept == 1


async def test_extract_committee_actions_unparseable_reply() -> None:
    pt = PromptTranscript(hearing_id=uuid.uuid4(), title="", segments=segs(), text="t")

    async def complete(model, transcript, instruction, max_tokens):
        return Completion(text="no json here", model=model, cost_usd=0.0, prompt_tokens=None, completion_tokens=None)

    out, _ = await ca.extract_committee_actions(complete, "m", pt)
    assert out == []
