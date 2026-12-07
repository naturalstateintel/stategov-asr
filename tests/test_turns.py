"""group_into_turns — pure grouping rules, no DB."""

from __future__ import annotations

import uuid

from legtrack_media.speakers.turns import GAP_MS, MAX_TURN_CHARS, group_into_turns


def _seg(idx, start, end, text, label="A", leg=None, method="voice_match"):
    return {
        "idx": idx, "start_ms": start, "end_ms": end, "text": text,
        "diarization_label": label, "legislator_id": leg, "source_method": method,
    }


def test_empty() -> None:
    assert group_into_turns([]) == []


def test_merges_consecutive_same_speaker() -> None:
    leg = uuid.uuid4()
    turns = group_into_turns([
        _seg(0, 0, 1000, "Hello.", leg=leg),
        _seg(1, 1100, 2000, "World.", leg=leg),
    ])
    assert len(turns) == 1
    t = turns[0]
    assert t.text == "Hello. World."
    assert t.utterance_count == 2
    assert (t.start_ms, t.end_ms) == (0, 2000)
    assert (t.seg_start_idx, t.seg_end_idx) == (0, 1)


def test_splits_on_label_change() -> None:
    assert len(group_into_turns([
        _seg(0, 0, 1000, "a", label="A"),
        _seg(1, 1000, 2000, "b", label="B"),
    ])) == 2


def test_splits_on_legislator_change() -> None:
    l1, l2 = uuid.uuid4(), uuid.uuid4()
    assert len(group_into_turns([
        _seg(0, 0, 1000, "a", label="A", leg=l1),
        _seg(1, 1000, 2000, "b", label="A", leg=l2),
    ])) == 2


def test_does_not_merge_across_source_method() -> None:
    # honesty: an 'unknown' utterance must never fold into a 'voice_match' turn.
    leg = uuid.uuid4()
    assert len(group_into_turns([
        _seg(0, 0, 1000, "a", leg=leg, method="voice_match"),
        _seg(1, 1000, 2000, "b", leg=leg, method="unknown"),
    ])) == 2


def test_splits_on_silence_gap() -> None:
    leg = uuid.uuid4()
    assert len(group_into_turns([
        _seg(0, 0, 1000, "a", leg=leg),
        _seg(1, 1000 + GAP_MS + 1, 5000, "b", leg=leg),
    ])) == 2


def test_splits_on_max_chars() -> None:
    leg = uuid.uuid4()
    turns = group_into_turns([
        _seg(0, 0, 1000, "x" * MAX_TURN_CHARS, leg=leg),
        _seg(1, 1100, 2000, "more", leg=leg),
    ])
    assert len(turns) == 2


def test_sorts_by_idx_defensively() -> None:
    leg = uuid.uuid4()
    turns = group_into_turns([
        _seg(1, 1100, 2000, "second", leg=leg),
        _seg(0, 0, 1000, "first", leg=leg),
    ])
    assert len(turns) == 1 and turns[0].text == "first second"
