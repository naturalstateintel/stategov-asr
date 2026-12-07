"""One-off: flag the backlog for doubled recordings (W1 dedup flagger).

Runs detect_doubling over every transcribed hearing and records the result in
``post_processing_flags`` (``dedup_result`` + ``dedup_checked``) plus an
``ingest_error`` "dedup:" note when flagged — exactly what the worker's
``_dedup_flag_pass`` does on new ingests. FLAG-ONLY: never trims or deletes.
Idempotent (merges into existing flags). Dry-run lists; --apply commits.

  uv run python scripts/backfill_dedup.py                # dry-run
  uv run python scripts/backfill_dedup.py --apply
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from sqlalchemy import select, update

from legtrack_media.db import sessionmaker
from legtrack_media.dedup import detect_doubling
from legtrack_media.models import Hearing, TranscriptSegment

log = logging.getLogger("backfill.dedup")


async def sweep(*, apply: bool) -> dict:
    sm = sessionmaker()
    async with sm() as db:
        ids = [
            r[0]
            for r in (
                await db.execute(select(TranscriptSegment.hearing_id).distinct())
            ).all()
        ]

    checked = 0
    flagged: list[tuple[str, float, str | None]] = []
    for hid in ids:
        async with sm() as db:
            hearing = (
                await db.execute(select(Hearing).where(Hearing.id == hid))
            ).scalar_one()
            segs = list(
                (
                    await db.execute(
                        select(
                            TranscriptSegment.text,
                            TranscriptSegment.start_ms,
                            TranscriptSegment.end_ms,
                        )
                        .where(TranscriptSegment.hearing_id == hid)
                        .order_by(TranscriptSegment.idx.asc())
                    )
                ).all()
            )
            res = detect_doubling(
                [{"text": t, "start_ms": s, "end_ms": e} for t, s, e in segs]
            )
            flag = {"score": res.score, "flagged": res.flagged}
            if res.duplicated_span_ms is not None:
                flag["duplicated_span_ms"] = list(res.duplicated_span_ms)
            if res.content_boundary_ms is not None:
                flag["content_boundary_ms"] = res.content_boundary_ms
            flags = dict(hearing.post_processing_flags or {})
            flags["dedup_result"] = flag
            flags["dedup_checked"] = True
            values: dict = {"post_processing_flags": flags}
            if res.flagged:
                note = (
                    f"dedup: possible doubled recording (2nd-half replay={res.score:.2f} "
                    f">= {res.threshold}); FLAGGED for review, not trimmed"
                )
                values["ingest_error"] = note[:500]
                flagged.append((str(hid), res.score, hearing.title))
            if apply:
                await db.execute(update(Hearing).where(Hearing.id == hid).values(**values))
                await db.commit()
        checked += 1
    return {"apply": apply, "checked": checked, "flagged": flagged}


def main() -> None:
    p = argparse.ArgumentParser(description="Flag the backlog for doubled recordings (flag-only).")
    p.add_argument("--apply", action="store_true", help="commit (default: dry-run)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stats = asyncio.run(sweep(apply=args.apply))
    mode = "APPLY" if stats["apply"] else "DRY-RUN"
    print(f"\n[{mode}] checked={stats['checked']} flagged={len(stats['flagged'])}")
    for hid, score, title in stats["flagged"]:
        print(f"  score={score:.2f}  {hid}  {(title or '')[:50]}")


if __name__ == "__main__":
    main()
