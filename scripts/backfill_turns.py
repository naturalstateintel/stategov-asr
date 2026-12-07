"""Backfill `transcript_turns` for all existing hearings (idempotent).

Run AFTER migration 0010. Each hearing is rebuilt in its own transaction via
speakers.turns.rebuild_turns_for_hearing (delete-and-recompute), so re-running is
safe and a failure on one hearing doesn't roll back the rest.

    python -m scripts.backfill_turns            # all hearings
    python -m scripts.backfill_turns --limit 5  # smoke-test a few first
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from sqlalchemy import select

from legtrack_media.db import session_scope
from legtrack_media.models import Hearing
from legtrack_media.speakers.turns import rebuild_turns_for_hearing

log = logging.getLogger("media.backfill_turns")


async def backfill(limit: int | None = None) -> dict:
    async with session_scope() as db:
        hearing_ids = list(
            (
                await db.execute(
                    select(Hearing.id).order_by(Hearing.date.desc().nullslast())
                )
            ).scalars().all()
        )
    if limit:
        hearing_ids = hearing_ids[:limit]

    total_turns = 0
    for hid in hearing_ids:
        try:
            async with session_scope() as db:
                n = await rebuild_turns_for_hearing(db, hid)
            total_turns += n
            log.info("hearing %s -> %d turns", hid, n)
        except Exception:  # noqa: BLE001
            log.exception("hearing %s -> FAILED (skipping)", hid)

    log.info(
        "backfill done: %d hearings, %d turns", len(hearing_ids), total_turns
    )
    return {"hearings": len(hearing_ids), "turns": total_turns}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    parser = argparse.ArgumentParser(
        description="Backfill transcript_turns for all hearings."
    )
    parser.add_argument("--limit", type=int, default=None, help="Only the N most recent")
    args = parser.parse_args()
    print("RESULT:", asyncio.run(backfill(limit=args.limit)))


if __name__ == "__main__":
    main()
