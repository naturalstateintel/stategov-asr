"""Unit tests for LLM chaptering (W4) — parsing, routing, hide-not-fake.

The network call is injected (`complete=`), so these run with no OpenRouter dep.
"""
from __future__ import annotations

import json

import pytest

from legtrack_media.chaptering import (
    Chapter,
    _trim_replay_tail,
    build_transcript_text,
    parse_chapters,
    segment_chapters,
    should_escalate,
)


def _mk(start, title, rationale="because"):
    return {"start_seconds": start, "title": title, "rationale": rationale}


def test_parse_valid_json_orders_and_parses_bills() -> None:
    raw = json.dumps([
        _mk(300, "HB1050 DHS Update"),
        _mk(0, "Call to Order"),
        _mk(900, "Public comment"),
    ])
    chapters = parse_chapters(raw, model="sonnet", transcript_seconds=3600)
    assert [c.start_seconds for c in chapters] == [0, 300, 900]   # sorted
    assert chapters[1].bill == "HB1050"                            # measure parsed
    assert chapters[0].bill is None
    assert all(c.model == "sonnet" for c in chapters)


def test_parse_tolerates_fenced_json_and_prose() -> None:
    raw = "Here are the chapters:\n```json\n" + json.dumps([_mk(0, "Intro")]) + "\n```"
    chapters = parse_chapters(raw, model="m")
    assert len(chapters) == 1 and chapters[0].title == "Intro"


def test_parse_malformed_returns_empty() -> None:
    assert parse_chapters("not json at all", model="m") == []
    assert parse_chapters("", model="m") == []
    assert parse_chapters('{"not": "a list"}', model="m") == []


def test_parse_drops_invalid_items_and_dedupes_starts() -> None:
    raw = json.dumps([
        _mk(0, "Good"),
        {"start_seconds": "x", "title": "bad start"},   # non-int start
        {"start_seconds": 60, "title": ""},              # empty title
        _mk(0, "Duplicate start"),                       # dup start dropped
        _mk(99999, "Out of range"),                      # > transcript dropped
    ])
    chapters = parse_chapters(raw, model="m", transcript_seconds=600)
    assert [c.title for c in chapters] == ["Good"]


def test_should_escalate_conditions() -> None:
    long = 2 * 3600
    few = [Chapter(0, "a", None, None, "s", None)]
    assert should_escalate(few, transcript_seconds=long) is True          # < 3 chapters
    # a 40-min gap with no boundary on a 2h transcript
    gappy = [Chapter(0, "a", None, None, "s", None), Chapter(120, "b", None, None, "s", None),
             Chapter(240, "c", None, None, "s", None)]
    assert should_escalate(gappy, transcript_seconds=long) is True
    # short hearing never escalates
    assert should_escalate(few, transcript_seconds=10 * 60) is False
    # well-distributed chapters on a long transcript: no escalation
    even = [Chapter(s, "x", None, None, "s", None) for s in range(0, long, 10 * 60)]
    assert should_escalate(even, transcript_seconds=long) is False


def test_build_transcript_text_downsamples_long_spanning_full_timeline() -> None:
    # A long transcript must be DOWNSAMPLED (not truncated) so the model sees the
    # whole hearing — else it chapters only the beginning (the 7.5h-hearing bug).
    segs = [
        {"start_ms": i * 60_000, "end_ms": i * 60_000 + 1000,
         "text": f"Segment {i} discussing a distinct legislative audit topic at some length.", "speaker": "S"}
        for i in range(300)  # 300 min of content
    ]
    body = build_transcript_text(segs, max_chars=3000)
    assert len(body) <= 3000
    assert "= 0s]" in body                 # start anchored
    assert "= 17940s]" in body             # end anchored (299*60s) — full span covered


def test_build_transcript_text_has_timestamps_and_speakers() -> None:
    segs = [
        {"start_ms": 0, "end_ms": 5000, "text": "Call to order.", "speaker": "Chair Smith"},
        {"start_ms": 65000, "text": "I move HB1050.", "speaker": "Rep. Jones"},
        {"start_ms": 70000, "text": "   ", "speaker": "x"},  # blank dropped
    ]
    body = build_transcript_text(segs)
    assert "Chair Smith: Call to order." in body
    assert "= 65s" in body and "Rep. Jones" in body
    assert body.count("\n") == 1  # blank-text segment dropped


@pytest.mark.asyncio
async def test_segment_chapters_with_injected_completion() -> None:
    segs = [
        {"start_ms": 0, "end_ms": 7_200_000, "text": "Call to order.", "speaker": "Chair"},
        {"start_ms": 600_000, "end_ms": 7_200_000, "text": "HB1050 discussion.", "speaker": "Rep"},
    ]

    async def fake_complete(model, messages):
        return json.dumps([_mk(0, "Call to Order"), _mk(600, "HB1050 DHS Update"), _mk(1800, "Public Comment")])

    chapters = await segment_chapters(object(), segs, complete=fake_complete)
    assert [c.title for c in chapters] == ["Call to Order", "HB1050 DHS Update", "Public Comment"]
    assert chapters[1].bill == "HB1050"


@pytest.mark.asyncio
async def test_segment_chapters_trims_doubled_recording() -> None:
    # A doubled recording (first copy + verbatim replay) must be trimmed to the
    # first copy before the LLM call, so chapters never land on the duplicate half.
    first = [
        {"start_ms": i * 10000, "end_ms": i * 10000 + 9000,
         "text": f"Distinct legislative remark alpha beta gamma item{i:02d} under review.", "speaker": "S"}
        for i in range(30)
    ]
    base = first[-1]["end_ms"]
    replay = [
        {"start_ms": base + i * 10000, "end_ms": base + i * 10000 + 9000,
         "text": first[i]["text"], "speaker": "S"}
        for i in range(30)
    ]
    seen = {}

    async def fake(model, messages):
        seen["body"] = messages[-1]["content"]
        return json.dumps([_mk(0, "A"), _mk(100, "B"), _mk(200, "C")])

    await segment_chapters(object(), first + replay, complete=fake)
    body = seen["body"]
    assert "= 0s]" in body                       # first copy present
    assert f"= {base // 1000}s]" not in body      # replayed second copy trimmed out


def _ch(start, title):
    return Chapter(start, title, None, None, "m", None)


def test_trim_replay_tail_drops_leaked_cluster() -> None:
    # Close-spaced body chapters, then the copy1->copy2 dead-air gap (~30min, the
    # largest), then copy2's leaked intro → the tail is dropped.
    chapters = [_ch(4, "Intro"), _ch(420, "Topic"), _ch(900, "Discussion"),
                _ch(2740, "Call to Order"), _ch(2830, "Membership")]
    out = _trim_replay_tail(chapters)
    assert [c.title for c in out] == ["Intro", "Topic", "Discussion"]


def test_trim_replay_tail_keeps_evenly_spaced() -> None:
    # No >15min gap → nothing dropped (a clean recording isn't affected).
    chapters = [_ch(s, "x") for s in range(0, 3600, 600)]
    assert len(_trim_replay_tail(chapters)) == len(chapters)


@pytest.mark.asyncio
async def test_segment_chapters_empty_on_completion_error() -> None:
    segs = [{"start_ms": 0, "end_ms": 1000, "text": "hi", "speaker": "x"}]

    async def boom(model, messages):
        raise RuntimeError("LLM down")

    assert await segment_chapters(object(), segs, complete=boom) == []  # hide-not-fake


@pytest.mark.asyncio
async def test_segment_chapters_escalates_on_weak_sonnet_result() -> None:
    # 2h transcript; Sonnet returns 1 chapter -> escalate -> Opus returns 4.
    segs = [{"start_ms": 0, "end_ms": 7_200_000, "text": "x", "speaker": "s"}]
    calls = []

    async def fake_complete(model, messages):
        calls.append(model)
        if "opus" in model:
            return json.dumps([_mk(0, "A"), _mk(1800, "B"), _mk(3600, "C"), _mk(5400, "D")])
        return json.dumps([_mk(0, "only one")])

    chapters = await segment_chapters(object(), segs, complete=fake_complete)
    assert len(chapters) == 4                       # took the Opus result
    assert any("opus" in m for m in calls)          # escalation happened
