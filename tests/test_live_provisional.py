"""Provisional live-capture records (live_provisional.py): the pure parts.

Which feed hearings qualify, the SLIQ calendar date, and how the feed's final turns become
segments. The DB flow (publish, adopt on ready, replace on handoff) is in
test_live_provisional_db.py.
"""
from __future__ import annotations

from datetime import date

from legtrack_media.live_provisional import (
    MARKER,
    ended_hearings,
    is_provisional,
    live_segments,
    sliq_date,
    without_marker,
)

TODAY = date(2026, 11, 17)
URL = "https://sg001-harmony.sliq.net/00284/Harmony/en/PowerBrowser/PowerBrowserV2/20261117/-1/{cid}"


def _feed(cid="34546", *, mode="live", status="ended", title="House Organizational Meeting", url=None):
    return {"id": cid, "mode": mode, "status": status, "title": title,
            "source_url": url if url is not None else URL.format(cid=cid)}


def _turn(conn, start, end, text, words=None, received="2026-11-17T15:00:00Z"):
    return {"connection_id": conn, "turn_id": start, "start_ms": start, "end_ms": end, "text": text,
            "received_at": received, "words": words}


def test_sliq_date_reads_the_powerbrowser_day():
    assert sliq_date(URL.format(cid="34546")) == date(2026, 11, 17)
    assert sliq_date("https://example.test/no/day/here") is None
    assert sliq_date(None) is None
    assert sliq_date("https://x/PowerBrowserV2/20261399/-1/1") is None


def test_only_live_hearings_sliq_reports_ended_qualify():
    feed = [
        _feed("34546"),
        _feed("34547", status="running"),
        _feed("34548", mode="archive"),
        _feed("34549", title="  "),
        _feed("abc"),
        _feed("34550", url="https://example.test/no-day"),
        _feed("34551", url=URL.format(cid="34551").replace("20261117", "20261101")),
    ]
    got = ended_hearings(feed, TODAY, lookback_days=2)
    assert [(e.content_id, e.title, e.date) for e in got] == [
        ("34546", "House Organizational Meeting", date(2026, 11, 17))]


def test_live_segments_drop_replayed_audio_and_name_no_one():
    turns = [
        _turn("a", 0, 4_000, "Call the meeting to order.",
              words=[{"text": "Call", "start_ms": 0, "end_ms": 300, "confidence": 0.9},
                     {"text": " ", "start_ms": 300, "end_ms": 310}]),
        _turn("a", 4_000, 9_000, "Roll call please."),
        _turn("a", 9_500, 9_600, "   "),
        # The reconnect replays the last turn, then carries on.
        _turn("b", 4_000, 9_000, "Roll call please."),
        _turn("b", 9_000, 12_000, "Representative Smith."),
    ]
    segs = live_segments(turns)
    assert [s["text"] for s in segs] == [
        "Call the meeting to order.", "Roll call please.", "Representative Smith."]
    assert [s["idx"] for s in segs] == [0, 1, 2]
    assert all(s["diarization_label"] is None and s["legislator_id"] is None for s in segs)
    assert all(s["source_method"] == "unknown" for s in segs)
    assert segs[0]["words"] == [{"text": "Call", "start_ms": 0, "end_ms": 300, "confidence": 0.9}]
    assert segs[1]["words"] is None


def test_marker_helpers():
    assert is_provisional({MARKER: {"clock": "live_capture"}})
    assert not is_provisional({})
    assert not is_provisional(None)
    assert without_marker({MARKER: {}, "live": {"status": "pending"}}) == {"live": {"status": "pending"}}
    assert without_marker(None) == {}
