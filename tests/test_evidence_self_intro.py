"""detect_self_intros + decide_disposition over fixture segments."""
from __future__ import annotations

from types import SimpleNamespace

from legtrack_media.speakers.evidence import decide_disposition, detect_self_intros


def _seg(idx, text, label="A", source_method="unknown"):
    return SimpleNamespace(idx=idx, text=text, diarization_label=label, source_method=source_method)


def _run(by_label, legislators=None, witnesses=None):
    findings = detect_self_intros(
        by_label, legislators=legislators or [], witnesses=witnesses or [], lexicon={}
    )
    for f in findings:
        f.disposition = decide_disposition(f)
    return findings


def test_witness_self_intro_suggests_external():
    by_label = {"F": [_seg(24, "My name is Paula Stone. I'm with department of human services")]}
    findings = _run(by_label)
    assert len(findings) == 1
    f = findings[0]
    assert f.proposed_name == "Paula Stone"
    assert f.resolved_legislator_id is None  # not on any roster -> external
    assert f.disposition == "suggest"


def test_legislator_self_intro_resolves_to_roster():
    roster = [{"id": "11111111-1111-1111-1111-111111111111", "full_name": "John Smith"}]
    by_label = {"B": [_seg(3, "My name is John Smith and I represent the committee")]}
    findings = _run(by_label, legislators=roster)
    assert len(findings) == 1
    f = findings[0]
    assert f.resolved_legislator_id == "11111111-1111-1111-1111-111111111111"
    assert f.disposition == "suggest"


def test_blob_segment_yields_no_finding():
    blob = ("Thank you Mr. Chair. " + ("filler words here. " * 30)
            + "my name is Chris Madison and Kendricks also spoke")
    by_label = {"B": [_seg(15, blob)]}
    assert _run(by_label) == []


def test_single_token_name_is_skipped():
    by_label = {"C": [_seg(2, "My name is Josh and that is all")]}
    findings = _run(by_label)
    # Either no finding survives as suggest, or it is explicitly skipped.
    assert all(f.disposition == "skip" for f in findings)


def test_first_self_intro_per_label_only():
    by_label = {
        "A": [
            _seg(1, "My name is Paula Stone with DHS"),
            _seg(9, "My name is Someone Else later on"),
        ]
    }
    findings = _run(by_label)
    assert len(findings) == 1
    assert findings[0].anchor_idx == 1
