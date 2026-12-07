"""Provisional hearing records from the live capture, readable about a minute after a hearing ends.

The archive record waits for the VPS download (about 30 minutes after adjournment) and then for
the live handoff, so a hearing the live service heard had nothing to read for 30 to 60 minutes.
This pass publishes the live service's final turns as soon as SLIQ reports the hearing ended:

  * The row gets ingest_status 'provisional', a placeholder arkleg_hearing_id
    (`live-sliq-<content id>`), SLIQ's title and calendar date, and a platform link resolved
    the same fail-safe way as the ready endpoint. It has no video or audio.
  * Its segments are the live turns on the live-capture clock (there is no video to seek), with
    no speaker labels, so every reader shows them unnamed. post_processing_flags["live_provisional"]
    marks segments that came from here; the public API reports them as `transcript_provisional`
    and withholds video and audio URLs while they stand.
  * No worker or handoff queue takes a 'provisional' row, so nothing is transcribed twice.

When the archive lands, /internal/hearings/ready adopts the provisional row (same SLIQ content
id): it takes the VPS identity and URLs and becomes 'downloaded' with the live flag pending, and
the handoff's merged transcript replaces the segments in place (or AssemblyAI batch does, when
the handoff rejects the live text). Whichever writes the record drops the provisional marker.

While a row is still provisional, a later pass replaces its segments when the feed reports more
final turns (finals that arrive after SLIQ says ended, or a hearing that resumed).

Runs inside media-api (main.py) every live_provisional_poll_seconds. Several replicas may run it:
a per-recording advisory lock, shared with the ready endpoint, keeps one row per recording.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import delete, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from . import live_feed
from .config import get_settings
from .db import session_scope
from .models import Hearing, TranscriptSegment
from .platform_link import resolve_platform_link

log = logging.getLogger("legtrack_media.live_provisional")

MARKER = "live_provisional"
PLACEHOLDER_PREFIX = "live-sliq-"
STATUS = "provisional"
_SLIQ_DAY = re.compile(r"/(20\d{2})(\d{2})(\d{2})/")
_CHAMBER_TZ = ZoneInfo("America/Chicago")


@dataclass(frozen=True)
class Ended:
    content_id: str
    title: str
    date: date


def is_provisional(flags: dict | None) -> bool:
    return bool(flags) and MARKER in flags


def without_marker(flags: dict | None) -> dict:
    return {k: v for k, v in (flags or {}).items() if k != MARKER}


async def lock_recording(db, content_id: str) -> None:
    """Serialize writers of one SLIQ recording until the transaction ends (publish vs ready)."""
    await db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": PLACEHOLDER_PREFIX + content_id})


def sliq_date(source_url: str | None) -> date | None:
    """The calendar day in a SLIQ PowerBrowser URL (.../PowerBrowserV2/20261117/-1/34546)."""
    m = _SLIQ_DAY.search(source_url or "")
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None


def ended_hearings(feed: list[dict], today: date, lookback_days: int) -> list[Ended]:
    """Live-captured hearings SLIQ reports ended, with the identity a row needs. Anything
    without a numeric content id, a title or a SLIQ date is left out: no row beats a guessed one."""
    out = []
    for h in feed:
        cid, title = str(h.get("id") or ""), (h.get("title") or "").strip()
        day = sliq_date(h.get("source_url"))
        if (h.get("mode") == "live" and h.get("status") == "ended" and cid.isdigit() and title
                and day is not None and today - timedelta(days=lookback_days) <= day <= today):
            out.append(Ended(cid, title, day))
    return out


def live_segments(turns: list[dict]) -> list[dict]:
    """The feed's final turns as transcript_segments rows, on the live-capture clock.

    A reconnect can replay audio the connection before it already heard, so a later connection
    keeps only turns that start after the earlier connections' coverage (the rule live_merge
    applies on the archive clock). No speaker label is set: live turns carry none, and a name
    is never guessed.
    """
    by_connection: dict[str, list[dict]] = defaultdict(list)
    for t in turns:
        if (t.get("text") or "").strip():
            by_connection[str(t.get("connection_id"))].append(t)
    kept, covered = [], -1
    for cid in sorted(by_connection, key=lambda c: min(t["start_ms"] for t in by_connection[c])):
        mine = [t for t in by_connection[cid] if t["start_ms"] >= covered]
        kept += mine
        if mine:
            covered = max(covered, max(t["end_ms"] for t in mine))
    kept.sort(key=lambda t: (t["start_ms"], t.get("received_at") or ""))
    segments = []
    for idx, t in enumerate(kept):
        words = [{"text": w["text"].strip(), "start_ms": int(w["start_ms"]), "end_ms": int(w["end_ms"]),
                  "confidence": w.get("confidence")}
                 for w in t.get("words") or [] if (w.get("text") or "").strip()]
        confidence = t.get("confidence")
        segments.append({
            "idx": idx,
            "start_ms": int(t["start_ms"]),
            "end_ms": int(t["end_ms"]),
            "text": t["text"].strip(),
            "diarization_label": None,
            "legislator_id": None,
            "confidence": float(confidence) if confidence is not None else None,
            "source_method": "unknown",
            "words": words or None,
        })
    return segments


def _marker(cov: dict) -> dict:
    return {"at": datetime.now(UTC).isoformat(), "clock": "live_capture",
            "final_segments": cov.get("final_segments"), "connections": cov.get("connections"),
            "last_received_at": cov.get("last_received_at")}


async def _write_segments(db, hearing_id, segments: list[dict]) -> None:
    await db.execute(delete(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing_id))
    await db.execute(TranscriptSegment.__table__.insert(), [{"hearing_id": hearing_id, **s} for s in segments])


async def publish(hearing: Ended, segments: list[dict], cov: dict) -> str:
    """Create the provisional row and its segments, unless any row already holds this recording."""
    meeting_id, slug = await resolve_platform_link(hearing.title, hearing.date)
    async with session_scope() as db:
        await lock_recording(db, hearing.content_id)
        held = (await db.execute(select(Hearing.id).where(
            Hearing.sliq_content_id == hearing.content_id, Hearing.jurisdiction == "AR",
            Hearing.superseded_by_hearing_id.is_(None)).limit(1))).first()
        if held is not None:
            return "held"
        hid = (await db.execute(
            pg_insert(Hearing).values(
                arkleg_hearing_id=PLACEHOLDER_PREFIX + hearing.content_id,
                platform_scheduled_meeting_id=meeting_id,
                arkleg_hearing_slug=slug,
                title=hearing.title,
                date=hearing.date,
                sliq_content_id=hearing.content_id,
                jurisdiction="AR",
                ingest_status=STATUS,
                post_processing_flags={MARKER: _marker(cov)},
            ).on_conflict_do_nothing(index_elements=["arkleg_hearing_id"]).returning(Hearing.id)
        )).scalar_one_or_none()
        if hid is None:
            return "held"
        await _write_segments(db, hid, segments)
    log.info("provisional record %s for SLIQ %s %s %s: %d segments",
             hid, hearing.content_id, hearing.date, hearing.title, len(segments))
    return "published"


async def refresh(hearing_id, segments: list[dict], cov: dict) -> str:
    """Replace a still-provisional row's segments with the feed's newer final turns."""
    async with session_scope() as db:
        row = (await db.execute(select(Hearing).where(Hearing.id == hearing_id).with_for_update())).scalar_one()
        if row.ingest_status != STATUS:
            return "held"
        await _write_segments(db, row.id, segments)
        await db.execute(update(Hearing).where(Hearing.id == row.id).values(
            post_processing_flags={**(row.post_processing_flags or {}), MARKER: _marker(cov)}))
    log.info("provisional record %s refreshed: %d segments", hearing_id, len(segments))
    return "refreshed"


async def publish_pass(today: date | None = None) -> dict[str, int]:
    """One check of the feed. Returns counters for logs and tests."""
    s = get_settings()
    counts = {"ended": 0, "published": 0, "refreshed": 0, "held": 0, "too_short": 0, "unchanged": 0}
    feed = await live_feed.hearings()
    if not feed:
        return counts
    today = today or datetime.now(_CHAMBER_TZ).date()
    ended = ended_hearings(feed, today, s.live_provisional_lookback_days)
    counts["ended"] = len(ended)
    if not ended:
        return counts
    async with session_scope() as db:
        rows = (await db.execute(
            select(Hearing.sliq_content_id, Hearing.id, Hearing.ingest_status, Hearing.post_processing_flags)
            .where(Hearing.sliq_content_id.in_([e.content_id for e in ended]), Hearing.jurisdiction == "AR",
                   Hearing.superseded_by_hearing_id.is_(None))
        )).all()
    held: dict[str, list] = defaultdict(list)
    for row in rows:
        held[row.sliq_content_id].append(row)
    for hearing in ended:
        mine = held.get(hearing.content_id, [])
        if any(r.ingest_status != STATUS for r in mine):
            counts["held"] += 1  # the archive record exists; it owns this recording now
            continue
        cov = await live_feed.coverage(hearing.content_id)
        if not cov or (cov.get("final_segments") or 0) < s.live_min_final_segments:
            counts["too_short"] += 1
            continue
        prior = mine[0] if mine else None
        if prior is not None:
            was = (prior.post_processing_flags or {}).get(MARKER) or {}
            if (was.get("final_segments"), was.get("last_received_at")) == (
                    cov.get("final_segments"), cov.get("last_received_at")):
                counts["unchanged"] += 1
                continue
        body = await live_feed.transcript(hearing.content_id)
        segments = live_segments((body or {}).get("segments") or [])
        if len(segments) < s.live_min_final_segments:
            counts["too_short"] += 1
            continue
        outcome = await (refresh(prior.id, segments, cov) if prior else publish(hearing, segments, cov))
        counts[outcome] += 1
    return counts


async def run_loop() -> None:
    interval = get_settings().live_provisional_poll_seconds
    log.info("provisional records: checking the live feed every %ss", interval)
    while True:
        try:
            counts = await publish_pass()
            if counts["published"] or counts["refreshed"]:
                log.info("provisional pass: %s", counts)
        except Exception:  # one bad pass must not stop the loop or the API
            log.exception("provisional pass failed")
        await asyncio.sleep(interval)
