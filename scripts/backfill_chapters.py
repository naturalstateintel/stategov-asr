"""One-off backfill: LLM-chapter recent already-transcribed hearings (W4).

Runs chapter_hearing over hearings that have transcript segments (recent first) so
the chapter rail shows LLM chapters without waiting for re-ingest. Idempotent
(chapter_hearing is DELETE-then-INSERT per hearing). Needs OPENROUTER_API_KEY +
DATABASE_URL. Dry-run only LISTS targets (no LLM spend); --apply does the calls.

  # dry-run (free — lists what would be chaptered):
  uv run python scripts/backfill_chapters.py --since 2026-05-01
  # apply (spends — Sonnet 4.6 ~ $0.04-0.30/hearing):
  uv run python scripts/backfill_chapters.py --since 2026-05-01 --apply
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import logging

from sqlalchemy import select

from legtrack_media.chaptering import chapter_hearing
from legtrack_media.config import get_settings
from legtrack_media.db import sessionmaker
from legtrack_media.models import Hearing, TranscriptSegment

log = logging.getLogger("backfill.chapters")


async def backfill(*, apply: bool, limit: int | None, since: dt.date | None,
                   missing_only: bool = False) -> dict:
    sm = sessionmaker()
    async with sm() as db:
        stmt = (
            select(Hearing.id, Hearing.date, Hearing.title)
            .where(Hearing.id.in_(select(TranscriptSegment.hearing_id).distinct()))
            .order_by(Hearing.date.desc().nullslast())
        )
        if since is not None:
            stmt = stmt.where(Hearing.date >= since)
        if missing_only:
            # Skip hearings the worker already chaptered (same flag the worker gates on).
            stmt = stmt.where(
                Hearing.post_processing_flags["chapters_populated"].astext.is_distinct_from("true")
            )
        if limit is not None:
            stmt = stmt.limit(limit)
        targets = (await db.execute(stmt)).all()

    if apply and not get_settings().chapter_api_key:
        raise SystemExit("OPENROUTER_CHAPTERING_API_KEY / OPENROUTER_API_KEY not set — refusing to --apply without a key.")

    total_chapters = 0
    processed = 0
    rows: list[tuple[str | None, int, str | None]] = []
    for hid, hdate, title in targets:
        if not apply:
            rows.append((hdate.isoformat() if hdate else None, 0, title))
            continue
        async with sm() as db:
            hearing = (
                await db.execute(select(Hearing).where(Hearing.id == hid))
            ).scalar_one()
            try:
                n = await chapter_hearing(hearing, db)
                if n:
                    hearing.post_processing_flags = {
                        **(hearing.post_processing_flags or {}),
                        "chapters_populated": True,
                        "chapter_count": n,
                    }
                await db.commit()
            except Exception:  # noqa: BLE001 — keep going through the backlog
                log.exception("chaptering failed for %s", hid)
                await db.rollback()
                continue
        processed += 1
        total_chapters += n
        if n:
            rows.append((hdate.isoformat() if hdate else None, n, title))
    return {
        "apply": apply,
        "target_hearings": len(targets),
        "processed": processed,
        "hearings_with_chapters": len([r for r in rows if r[1] > 0]) if apply else len(targets),
        "total_chapters": total_chapters,
        "sample": rows[:30],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Backfill LLM chapters (W4) over recent transcribed hearings.")
    p.add_argument("--apply", action="store_true", help="make the LLM calls + commit (default: list targets only)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--since", type=lambda s: dt.date.fromisoformat(s), default=None, help="YYYY-MM-DD lower bound")
    p.add_argument("--missing-only", action="store_true", help="only hearings without chapters_populated")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    stats = asyncio.run(backfill(apply=args.apply, limit=args.limit, since=args.since, missing_only=args.missing_only))
    mode = "APPLY" if stats["apply"] else "DRY-RUN (no LLM calls)"
    print(
        f"\n[{mode}] target_hearings={stats['target_hearings']} processed={stats['processed']} "
        f"hearings_with_chapters={stats['hearings_with_chapters']} total_chapters={stats['total_chapters']}"
    )
    for hdate, n, title in stats["sample"]:
        suffix = f"  {n:>2} chapters" if stats["apply"] else ""
        print(f"  {hdate}{suffix}  {title or ''}")


if __name__ == "__main__":
    main()
