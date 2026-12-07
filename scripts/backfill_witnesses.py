"""One-off backfill: capture SLIQ witnesses (W2) for already-ingested hearings.

Runs ``capture_witnesses`` over every hearing that has a ``sliq_content_id`` —
recent first — so the witness rail un-hides for the backlog without
re-transcribing anything. Idempotent: ``capture_witnesses`` is DELETE-then-INSERT
per hearing, so re-running yields the same row set.

Mirrors the other ``scripts/backfill_*.py`` one-offs. Reads ``DATABASE_URL`` from
the environment (point it at the media DB; the config validator coerces a
``postgresql://`` URL to asyncpg). Needs outbound access to SLIQ GetNewData.

Usage:
  uv run python scripts/backfill_witnesses.py                 # dry-run (no writes)
  uv run python scripts/backfill_witnesses.py --apply         # commit
  uv run python scripts/backfill_witnesses.py --apply --since 2026-05-01
  uv run python scripts/backfill_witnesses.py --apply --limit 50
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import logging

from sqlalchemy import select

from legtrack_media.db import sessionmaker
from legtrack_media.models import Hearing
from legtrack_media.witnesses import capture_witnesses

log = logging.getLogger("backfill.witnesses")


async def backfill(
    *, apply: bool, limit: int | None, since: dt.date | None
) -> dict:
    sm = sessionmaker()

    # 1) Gather target hearings (recent first) in one read-only pass.
    async with sm() as db:
        stmt = (
            select(Hearing.id, Hearing.date, Hearing.title)
            .where(Hearing.sliq_content_id.is_not(None))
            .order_by(Hearing.date.desc().nullslast())
        )
        if since is not None:
            stmt = stmt.where(Hearing.date >= since)
        if limit is not None:
            stmt = stmt.limit(limit)
        targets = (await db.execute(stmt)).all()

    total_witnesses = 0
    processed = 0
    with_rows: list[tuple[str, str | None, int, str | None]] = []

    # 2) One session per hearing so a single SLIQ hiccup can't roll back the rest.
    for hid, hdate, title in targets:
        async with sm() as db:
            hearing = (
                await db.execute(select(Hearing).where(Hearing.id == hid))
            ).scalar_one()
            try:
                count = await capture_witnesses(hearing, db)
            except Exception:  # noqa: BLE001 — keep going through the backlog
                log.exception("capture_witnesses failed for %s", hid)
                await db.rollback()
                continue
            if apply:
                await db.commit()
            else:
                await db.rollback()
        processed += 1
        total_witnesses += count
        if count:
            with_rows.append(
                (str(hid), hdate.isoformat() if hdate else None, count, title)
            )

    return {
        "apply": apply,
        "target_hearings": len(targets),
        "processed": processed,
        "hearings_with_witnesses": len(with_rows),
        "total_witnesses": total_witnesses,
        "sample": with_rows[:20],
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Backfill SLIQ witnesses (W2) over hearings with a sliq_content_id."
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="commit writes (default: dry-run, rolls back)",
    )
    p.add_argument("--limit", type=int, default=None, help="cap number of hearings")
    p.add_argument(
        "--since",
        type=lambda s: dt.date.fromisoformat(s),
        default=None,
        help="YYYY-MM-DD lower bound on hearing date (recent window)",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    stats = asyncio.run(
        backfill(apply=args.apply, limit=args.limit, since=args.since)
    )
    mode = "APPLY" if stats["apply"] else "DRY-RUN"
    print(
        f"\n[{mode}] target_hearings={stats['target_hearings']} "
        f"processed={stats['processed']} "
        f"hearings_with_witnesses={stats['hearings_with_witnesses']} "
        f"total_witnesses={stats['total_witnesses']}"
    )
    for hid, hdate, count, title in stats["sample"]:
        print(f"  {hdate}  {count:>3}  {hid}  {title or ''}")


if __name__ == "__main__":
    main()
