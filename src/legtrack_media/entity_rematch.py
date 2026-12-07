"""CLI: re-run the entity-correction pass (W3) over already-transcribed hearings.

Lets a grown lexicon / roster re-correct the backlog without re-transcribing.
Idempotent (apply_corrections corrects from the preserved raw_text and replaces
pending queue rows). Dry-run by default; --apply commits. Mirrors rematch.py.

  uv run python -m legtrack_media.entity_rematch                 # dry-run
  uv run python -m legtrack_media.entity_rematch --apply
  uv run python -m legtrack_media.entity_rematch --apply --since 2026-05-01
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import logging

from sqlalchemy import select

from .db import sessionmaker
from .entity_correction import apply_corrections
from .models import Hearing, TranscriptSegment

log = logging.getLogger("media.entity_rematch")


async def rematch(*, apply: bool, limit: int | None, since: dt.date | None) -> dict:
    sm = sessionmaker()
    # Target hearings that actually have transcript segments (recent first).
    async with sm() as db:
        stmt = (
            select(Hearing.id, Hearing.date, Hearing.title)
            .where(
                Hearing.id.in_(
                    select(TranscriptSegment.hearing_id).distinct()
                )
            )
            .order_by(Hearing.date.desc().nullslast())
        )
        if since is not None:
            stmt = stmt.where(Hearing.date >= since)
        if limit is not None:
            stmt = stmt.limit(limit)
        targets = (await db.execute(stmt)).all()

    totals = {"hearings": len(targets), "auto_applied": 0, "queued": 0}
    rows: list[tuple[str | None, int, int, str | None]] = []
    for hid, hdate, title in targets:
        async with sm() as db:
            hearing = (
                await db.execute(select(Hearing).where(Hearing.id == hid))
            ).scalar_one()
            try:
                stats = await apply_corrections(hearing, db, dry_run=not apply)
            except Exception:  # noqa: BLE001 — keep going through the backlog
                log.exception("entity correction failed for %s", hid)
                await db.rollback()
                continue
            if apply:
                await db.commit()
        totals["auto_applied"] += stats["auto_applied"]
        totals["queued"] += stats["queued"]
        if stats["auto_applied"] or stats["queued"]:
            rows.append((hdate.isoformat() if hdate else None, stats["auto_applied"], stats["queued"], title))
    totals["sample"] = rows[:20]
    return totals


def main() -> None:
    p = argparse.ArgumentParser(description="Re-run entity correction (W3) over the backlog.")
    p.add_argument("--apply", action="store_true", help="commit (default: dry-run)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--since", type=lambda s: dt.date.fromisoformat(s), default=None)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    t = asyncio.run(rematch(apply=args.apply, limit=args.limit, since=args.since))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(
        f"\n[{mode}] hearings={t['hearings']} auto_applied={t['auto_applied']} queued={t['queued']}"
    )
    for hdate, applied, queued, title in t["sample"]:
        print(f"  {hdate}  applied={applied:<3} queued={queued:<3}  {title or ''}")


if __name__ == "__main__":
    main()
