"""Chair-recognition detector: unique-roster + 1:1-label gates on real shapes."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from legtrack_media.speakers.evidence import decide_disposition, run_evidence_pass
from legtrack_media.speakers.evidence.chair_recognition import detect_chair_recognitions

ROSTER = [
    {"id": "u-tucker", "full_name": "Clarke Tucker"},
    {"id": "u-flowers", "full_name": "Vivian Flowers"},
    {"id": "u-dotson", "full_name": "Jim Dotson"},
]


def _seg(idx, text, label, source_method="unknown"):
    return SimpleNamespace(idx=idx, text=text, diarization_label=label, source_method=source_method)


def _detect(ordered, targets, roster=ROSTER):
    findings = detect_chair_recognitions(ordered, set(targets), legislators=roster)
    for f in findings:
        f.disposition = decide_disposition(f)
    return findings


def test_happy_recognition_suggests_legislator_on_next_label():
    ordered = [
        _seg(1, "Senator Tucker, you're recognized", "C"),
        _seg(2, "Thank you, Mr. Chair. On the bill, I move do pass", "A"),
    ]
    findings = _detect(ordered, targets={"A"})
    assert len(findings) == 1
    f = findings[0]
    assert f.label == "A" and f.resolved_legislator_id == "u-tucker"
    assert f.signal == "chair_recognition" and f.disposition == "suggest"


def test_catch_all_label_is_dropped():
    # Two different recognized names both land on label F -> F is a catch-all.
    ordered = [
        _seg(1, "Senator Flowers, you're recognized", "C"),
        _seg(2, "Thank you", "F"),
        _seg(3, "Representative Dotson, you're recognized", "C"),
        _seg(4, "Thank you", "F"),
    ]
    assert _detect(ordered, targets={"F"}) == []


def test_garbage_name_does_not_resolve():
    ordered = [
        _seg(1, "the chair recognizes representative makes.", "C"),
        _seg(2, "uh", "A"),
    ]
    assert _detect(ordered, targets={"A"}) == []


def test_seat_reference_fails_closed():
    ordered = [
        _seg(1, "the chair recognizes the gentleman from Pulaski", "C"),
        _seg(2, "thank you", "A"),
    ]
    assert _detect(ordered, targets={"A"}) == []


def test_target_must_be_eligible_pending_label():
    ordered = [
        _seg(1, "Senator Tucker, you're recognized", "C"),
        _seg(2, "thank you", "A"),
    ]
    # A is not in the eligible set (e.g. it was voice-matched) -> no suggestion.
    assert _detect(ordered, targets={"Z"}) == []


def test_gap_too_large_yields_no_target():
    ordered = [
        _seg(1, "Senator Tucker, you're recognized", "C"),
        _seg(2, "still the chair talking", "C"),
        _seg(3, "more chair", "C"),
        _seg(7, "finally someone else", "A"),
    ]
    # next different label is 6 idx away (> MAX_GAP) -> no binding.
    assert _detect(ordered, targets={"A"}) == []


@pytest.mark.asyncio
async def test_shadow_pass_counts_chair_recognition():
    segs = [
        _seg(1, "Senator Tucker, you're recognized", "C"),
        _seg(2, "Thank you, Mr. Chair, on the bill", "A"),
    ]
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=segs,
        pending_labels={"A"}, legislators=ROSTER, witnesses=[], lexicon={}, mode="shadow",
    )
    assert stats["chair_recognition_found"] == 1
    assert stats["suggest_chair_recognition"] == 1
    assert stats["injected"] == 0  # shadow injects nothing
    assert "Clarke Tucker" in stats["suggest_legislators"]
