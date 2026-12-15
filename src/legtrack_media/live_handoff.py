"""Record transcripts from the live capture, so a hearing live heard is not paid for twice.

For each `downloaded` hearing flagged `post_processing_flags["live"]["status"] == "pending"`
(set by the ready endpoint, see live_feed.py), the ASR box fetches the live service's transcript
and runs transcribe_turns.py --live: live words placed on the recording's clock, whisper only on
probes and the stretches live missed, our own speaker turns on top. The result is written like a
local transcript (local_transcription.persist, provider "live"), and the worker carries on with
speakers, moments and the rest as for any transcript.

When live_merge's check rejects the live text, or the run fails, the flag becomes "rejected" and
the worker submits the hearing to AssemblyAI batch on its next poll. A hearing still pending
after live_handoff_wait_minutes goes to batch too, and this job stops considering it.

Run on the ASR box (self-hosted ASR worker) as the stategov-live-handoff user service:
  python -m legtrack_media.live_handoff --loop --host local
One hearing, writing nothing:
  python -m legtrack_media.live_handoff --hearing <uuid> --dry-run --host local
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shlex
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update

from .config import get_settings
from .db import session_scope
from .local_transcription import DEFAULT_HOST, LOCAL_HOST, REMOTE_DIR, _ssh, persist
from .models import Hearing
from .transcription import utterances_to_segments

log = logging.getLogger("media.live_handoff")

LIVE_PENDING = {"live": {"status": "pending"}}
STATS = ("duration_s", "live_s", "gap_s", "probes", "probe_agreement")
RETRY_DELAY_S = 5.0


def live_queue():
    """Pending live hearings still inside the wait window, oldest first."""
    wait = get_settings().live_handoff_wait_minutes
    return (
        select(Hearing)
        .where(
            Hearing.ingest_status == "downloaded",
            Hearing.assemblyai_transcript_id.is_(None),
            Hearing.superseded_by_hearing_id.is_(None),
            # Video-first ready (VPS fast path): wait for the MP3 to land.
            Hearing.audio_url.isnot(None),
            Hearing.post_processing_flags.contains(LIVE_PENDING),
            Hearing.ingest_status_at > datetime.now(UTC) - timedelta(minutes=wait),
        )
        .order_by(Hearing.ingest_status_at.asc())
    )


async def remote_live_transcribe(host: str, hearing: Hearing, feed: str) -> dict:
    """Fetch the live transcript on `host` and run transcribe_turns.py --live there (resumable)."""
    hid = hearing.id
    live_url = f"{feed.rstrip('/')}/api/transcript?hearing_id={hearing.sliq_content_id}"
    out = f"out-live/{hid}.json"
    run = (f"cd {REMOTE_DIR} && (test -s {out} || (curl -sSfL --retry 3 -o live/{hid}.json {shlex.quote(live_url)}"
           f" && .venv/bin/python transcribe_turns.py {shlex.quote(hearing.audio_url)} {out}"
           f" --live live/{hid}.json > logs/{hid}.live.log 2>&1)) && cat {out}")
    await _ssh(host, f"mkdir -p {REMOTE_DIR}/out-live {REMOTE_DIR}/live {REMOTE_DIR}/logs")
    return json.loads(await _ssh(host, run))


def summary(live: dict) -> dict:
    connections = live.get("connections") or {}
    return {**{k: live.get(k) for k in STATS}, "gaps": len(live.get("gaps") or []),
            "connections": len(connections), "placed": sum(1 for c in connections.values() if c.get("placed"))}


async def mark(hearing_id: uuid.UUID, flag: dict) -> None:
    """Set the hearing's `live` flag, under the row lock persist also takes."""
    async with session_scope() as db:
        hearing = (await db.execute(select(Hearing).where(Hearing.id == hearing_id).with_for_update())).scalar_one()
        flags = {**(hearing.post_processing_flags or {}), "live": flag}
        await db.execute(update(Hearing).where(Hearing.id == hearing_id).values(post_processing_flags=flags))


async def one(host: str, hearing: Hearing, feed: str, dry_run: bool) -> str:
    log.info("→ live record %s %s %s (live %s)", hearing.id, hearing.date, hearing.title, hearing.sliq_content_id)
    at = datetime.now(UTC).isoformat()
    try:
        if not hearing.audio_url or not hearing.sliq_content_id:
            raise ValueError("no audio_url or sliq_content_id")
        try:
            result = await remote_live_transcribe(host, hearing, feed)
        except Exception as first_exc:
            log.warning("  live record attempt 1 failed for %s (%s); retrying once", hearing.id, first_exc)
            if RETRY_DELAY_S > 0:
                await asyncio.sleep(RETRY_DELAY_S)
            result = await remote_live_transcribe(host, hearing, feed)
    except Exception as exc:  # the hearing goes to batch; it must not wait out the window on a broken run
        log.exception("  live record failed for %s", hearing.id)
        if not dry_run:
            await mark(hearing.id, {"status": "rejected", "reason": f"handoff failed: {str(exc)[-300:]}", "at": at})
        return "failed"
    live = result["meta"].get("live") or {}
    gate = live.get("gate") or {}
    stats = summary(live)
    log.info("  live: %s gate=%s %s", stats, gate.get("passed"), gate.get("reason") or "")
    if dry_run:
        print(json.dumps({"hearing": str(hearing.id), "segments": len(utterances_to_segments(result["utterances"])),
                          "gate": gate, **stats, "seconds": result["meta"].get("seconds")}))
        return "dry_run"
    if not gate.get("passed"):
        await mark(hearing.id, {"status": "rejected", "reason": gate.get("reason"), "at": at, **stats})
        return "rejected"
    return await persist(hearing.id, result, provider="live", flags_extra={"live": {"status": "used", "at": at, **stats}})


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hearing", help="one media hearings.id (any status); default: the pending live queue")
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"SSH target that runs transcribe_turns.py, or '{LOCAL_HOST}'")
    ap.add_argument("--loop", action="store_true", help="keep checking the queue")
    ap.add_argument("--interval", type=int, default=300, help="seconds between queue checks with --loop")
    ap.add_argument("--dry-run", action="store_true", help="transcribe and print; write nothing")
    a = ap.parse_args()
    feed = get_settings().live_feed_url
    if not feed:
        ap.error("LIVE_FEED_URL is not set")
    while True:
        async with session_scope() as db:
            if a.hearing:
                h = await db.get(Hearing, uuid.UUID(a.hearing))
                queue = [h] if h is not None else []
            else:
                queue = list((await db.execute(live_queue().limit(20))).scalars().all())
        if queue or not a.loop:
            log.info("queue: %d live hearing(s) waiting", len(queue))
        for h in queue:
            log.info("  outcome: %s", await one(a.host, h, feed, a.dry_run))
        if not a.loop or a.hearing:
            return
        await asyncio.sleep(a.interval)


if __name__ == "__main__":
    asyncio.run(_main())
