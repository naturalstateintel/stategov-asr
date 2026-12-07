"""Conservative dup-detector — pure-function tests (no DB, no network).

A doubled fixture (2nd half replays the 1st) flags; a clean fixture does not;
the detector only ever FLAGS (returns a score + bool + advisory span), never
deletes.
"""

from __future__ import annotations

from legtrack_media.dedup import FLAG_THRESHOLD, detect_doubling


def _seg(i: int, text: str) -> dict:
    return {"text": text, "start_ms": i * 1000, "end_ms": i * 1000 + 900}


# A varied first-half "proceeding": distinct, non-boilerplate sentences so the
# 5-gram shingles are specific (boilerplate would not be a fair calibration).
_FIRST_HALF_TEXT = [
    "The committee will come to order and we will begin with roll call this morning",
    "Senator Dismang moves to adopt the agenda as circulated to all the members present",
    "Representative Wooten seconds the motion and asks about the fiscal impact statement",
    "Director Wright explains the foster care caseload reduction over the last quarter",
    "The proposed appropriation increases funding for community based mental health services",
    "Members discuss the rural broadband expansion grant and its matching requirements",
    "A witness from the department testifies about staffing shortages in child welfare",
    "The chair recognizes the gentleman from Pulaski county for a brief question period",
    "We turn now to House Bill ten fifty regarding the separation of certain offices",
    "The sponsor walks through each section of the bill and the proposed amendments today",
]


def _doubled_segments() -> list[dict]:
    """First half, then the SAME text again (a doubled recording)."""
    segs: list[dict] = []
    for i, t in enumerate(_FIRST_HALF_TEXT):
        segs.append(_seg(i, t))
    # Replay — re-transcription is fuzzy in the wild, but byte-identical here is a
    # strict superset of "fuzzy overlap >= 0.45", so it correctly trips the flag.
    n = len(_FIRST_HALF_TEXT)
    for i, t in enumerate(_FIRST_HALF_TEXT):
        segs.append(_seg(n + i, t))
    return segs


def _clean_segments() -> list[dict]:
    """A single continuous proceeding — 2nd half is fresh content."""
    second_half = [
        "Committee members vote on the amendment and the clerk records each response",
        "The auditor presents findings on the county road maintenance contract overruns",
        "A representative raises a point of order regarding the germaneness of the amendment",
        "The bill is referred back to subcommittee for further study before final action",
        "Public comment opens and three constituents address the panel on zoning concerns",
        "Staff distribute the revised fiscal note reflecting the adopted amendment changes",
        "The next agenda item concerns the renewal of the interagency data sharing accord",
        "An expert witness describes the methodology behind the workforce projection model",
        "The chair thanks the witnesses and reminds members of the deadline for filings",
        "With no further business before the committee the meeting stands adjourned today",
    ]
    segs: list[dict] = []
    for i, t in enumerate(_FIRST_HALF_TEXT):
        segs.append(_seg(i, t))
    n = len(_FIRST_HALF_TEXT)
    for i, t in enumerate(second_half):
        segs.append(_seg(n + i, t))
    return segs


def test_doubled_fixture_is_flagged() -> None:
    result = detect_doubling(_doubled_segments())
    assert result.flagged is True
    assert result.score >= FLAG_THRESHOLD
    # The detector reports an advisory span over the replayed tail, never a delete.
    assert result.duplicated_span_ms is not None
    start, end = result.duplicated_span_ms
    assert end >= start


def test_clean_fixture_is_not_flagged() -> None:
    result = detect_doubling(_clean_segments())
    assert result.flagged is False
    assert result.score < FLAG_THRESHOLD
    assert result.duplicated_span_ms is None


def test_short_transcript_is_never_flagged() -> None:
    # Below the min-segment floor the half-vs-half compare is too noisy to judge.
    segs = [_seg(i, t) for i, t in enumerate(_FIRST_HALF_TEXT)]  # 10 < 20
    result = detect_doubling(segs)
    assert result.flagged is False
    assert result.score == 0.0
    assert any("too_few_segments" in r for r in result.reasons)


def test_boilerplate_repetition_does_not_trip_the_flag() -> None:
    # A clean meeting where short procedural phrases recur ("thank you", "no
    # objection") must NOT be mistaken for a doubled recording — len>2 word
    # filtering + 5-gram specificity keeps boilerplate below threshold.
    second_half = [
        "Thank you so much for that detailed and very thorough answer to my question",
        "Is there any objection to adopting the consent calendar as it stands before us",
        "Hearing none the consent calendar is adopted and we proceed to the next matter",
        "The gentlelady from Benton is recognized to present her amendment to the panel",
        "Could the witness please clarify the timeline for implementing the new program",
        "We appreciate the agency providing these updated numbers ahead of todays meeting",
        "The motion carries on a voice vote and the bill advances with a do pass recommend",
        "Let the record reflect that a quorum is present for the conduct of business today",
        "I yield the balance of my time back to the chair of this distinguished committee",
        "Without objection the committee will stand in recess until one thirty this afternoon",
    ]
    segs = [_seg(i, t) for i, t in enumerate(_FIRST_HALF_TEXT)]
    n = len(_FIRST_HALF_TEXT)
    for i, t in enumerate(second_half):
        segs.append(_seg(n + i, t))
    result = detect_doubling(segs)
    assert result.flagged is False


def test_detector_is_pure_no_mutation() -> None:
    segs = _doubled_segments()
    snapshot = [dict(s) for s in segs]
    detect_doubling(segs)
    # Input list untouched — the detector never deletes/mutates.
    assert segs == snapshot


def test_calibration_threshold_value() -> None:
    # Lock the calibrated threshold so a future edit can't silently loosen it.
    assert FLAG_THRESHOLD == 0.45


# ---------------------------------------------------------------------------
# content_duration_ms_for — the shared player-clamp helper (public + admin)
# ---------------------------------------------------------------------------

from legtrack_media.dedup import (
    content_duration_ms_for,
    replay_start_ms,
    stored_dedup,
    trim_to_content,
)


def test_content_duration_not_flagged_falls_back_to_full() -> None:
    assert content_duration_ms_for(1000, None) == 1000
    assert content_duration_ms_for(1000, {}) == 1000
    assert content_duration_ms_for(1000, {"dedup_result": {"flagged": False}}) == 1000


def test_content_duration_flagged_prefers_boundary() -> None:
    flags = {
        "dedup_result": {
            "flagged": True,
            "content_boundary_ms": 8_209_080,
            "duplicated_span_ms": [11_160_900, 17_528_370],
        }
    }
    assert content_duration_ms_for(17_531_221, flags) == 8_209_080


def test_content_duration_flagged_span_fallback() -> None:
    flags = {"dedup_result": {"flagged": True, "duplicated_span_ms": [4_615_830, 7_125_670]}}
    assert content_duration_ms_for(7_125_670, flags) == 4_615_830


def test_content_duration_flagged_without_usable_boundary() -> None:
    # Older flags may carry neither value — fall back to the full duration.
    assert content_duration_ms_for(500, {"dedup_result": {"flagged": True}}) == 500
    assert (
        content_duration_ms_for(
            500, {"dedup_result": {"flagged": True, "content_boundary_ms": 0}}
        )
        == 500
    )


def test_stored_dedup_shapes() -> None:
    assert stored_dedup(None) == {}
    assert stored_dedup({"dedup_result": None}) == {}
    assert stored_dedup({"dedup_result": {"flagged": True}}) == {"flagged": True}


# ── read-time trim of the replayed half ──────────────────────────────────────


class _Seg:
    def __init__(self, start_ms: int) -> None:
        self.start_ms = start_ms


_DOUBLED_FLAGS = {
    "dedup_result": {"flagged": True, "content_boundary_ms": 4_615_830}
}


def test_replay_start_ms_flagged() -> None:
    assert replay_start_ms(7_129_000, _DOUBLED_FLAGS) == 4_615_830


def test_replay_start_ms_not_flagged() -> None:
    assert replay_start_ms(7_129_000, {"dedup_result": {"flagged": False}}) is None
    assert replay_start_ms(7_129_000, None) is None


def test_replay_start_ms_boundary_outside_recording() -> None:
    # A boundary at/after the full duration hides nothing.
    flags = {"dedup_result": {"flagged": True, "content_boundary_ms": 7_129_000}}
    assert replay_start_ms(7_129_000, flags) is None
    assert replay_start_ms(None, _DOUBLED_FLAGS) is None


def test_trim_to_content_drops_replayed_half() -> None:
    segs = [_Seg(0), _Seg(4_615_829), _Seg(4_615_830), _Seg(6_000_000)]
    trimmed = trim_to_content(segs, 7_129_000, _DOUBLED_FLAGS)
    # Straddling-the-boundary start (4_615_829) is kept; at/after it is dropped.
    assert [s.start_ms for s in trimmed] == [0, 4_615_829]


def test_trim_to_content_noop_when_not_flagged() -> None:
    segs = [_Seg(0), _Seg(6_000_000)]
    assert trim_to_content(segs, 7_129_000, None) is segs


# ── tripled recordings: boundary = FIRST replay start, not the midpoint ──────
# Minutes-scale timing (the offset detector ignores repeats < 10 min apart).

_LINE_SPACING_MS = 3 * 60_000          # one distinctive line every 3 min
_COPY_OFFSET_MS = 65 * 60_000          # each copy starts 65 min after the last


def _timed_copy(copy_index: int) -> list[dict]:
    base = copy_index * _COPY_OFFSET_MS
    return [
        {
            "text": t,
            "start_ms": base + i * _LINE_SPACING_MS,
            "end_ms": base + i * _LINE_SPACING_MS + 30_000,
        }
        for i, t in enumerate(_FIRST_HALF_TEXT)
    ]


def test_tripled_recording_boundary_is_first_replay_start() -> None:
    # Three copies: the half-vs-half midpoint lands inside copy 2, so the old
    # gap/midpoint boundary was one full copy too late (Joint Auditing 6/5).
    segs = _timed_copy(0) + _timed_copy(1) + _timed_copy(2)
    result = detect_doubling(segs)
    assert result.flagged is True
    assert result.content_boundary_ms == _COPY_OFFSET_MS


def test_doubled_recording_boundary_via_offset() -> None:
    segs = _timed_copy(0) + _timed_copy(1)
    result = detect_doubling(segs)
    assert result.flagged is True
    assert result.content_boundary_ms == _COPY_OFFSET_MS


def test_offset_detector_ignores_local_repeats() -> None:
    from legtrack_media.dedup import _replay_offset_ms

    # The same formulaic line recurring every ~2 min (county-audit style) is
    # below the 10-min floor — no replay offset, callers fall back to gaps.
    segs = [
        {"text": _FIRST_HALF_TEXT[0], "start_ms": i * 120_000, "end_ms": i * 120_000 + 30_000}
        for i in range(30)
    ]
    assert _replay_offset_ms(segs) is None
