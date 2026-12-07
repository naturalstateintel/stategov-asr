"""The daily moments hand-off check (specs/legacy-app-retirement-blockers.md).

The legacy daily job may only be switched off after the core has produced
moments on its own for a full week with no gap. This check is that evidence:
for each Chicago calendar day D, take every hearing that became ready that day
(eligible for moments by the same rules the sweep uses) and ask whether it has
moments now, from any source, or a terminal core outcome (the gate emptied it,
a non-official proceeding, no segments). A hearing still waiting, failed or
held back by the budget is a gap.

The check for day D runs once D is a full day behind (from Chicago midnight
at the end of D+1), so every hearing had at least a day. One row per day lands
in ai_handoff_checks; the streak of clean days is served by
/api/modules/media/ai/status and watched by stategov-ops.

    uv run python -m legtrack_media.ai_content.handoff [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import exists, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import session_scope
from ..models import AiHandoffCheck, Hearing, HearingMoment, TranscriptSegment
from .budget import CHICAGO
from .moments import is_non_official
from .sweep import FLAG_KEY, READY_STATUSES, TERMINAL, jurisdictions

log = logging.getLogger("media.ai_content.handoff")

FEATURE = "moments"


def chicago_day_bounds(d: date) -> tuple[datetime, datetime]:
    start = datetime(d.year, d.month, d.day, tzinfo=CHICAGO)
    return start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC)


def due_check_date(now: datetime | None = None) -> date:
    """The most recent day whose check is due: two Chicago days back."""
    local = (now or datetime.now(UTC)).astimezone(CHICAGO).date()
    return local - timedelta(days=2)


async def run_check(db: AsyncSession, d: date) -> AiHandoffCheck:
    start, end = chicago_day_bounds(d)
    rows = (
        await db.execute(
            select(Hearing).where(
                Hearing.superseded_by_hearing_id.is_(None),
                Hearing.jurisdiction.in_(jurisdictions()),
                Hearing.ingest_status.in_(READY_STATUSES),
                Hearing.ingest_status_at >= start,
                Hearing.ingest_status_at < end,
                Hearing.video_url.is_not(None),
                exists().where(TranscriptSegment.hearing_id == Hearing.id),
            )
        )
    ).scalars().all()
    eligible = [h for h in rows if not is_non_official(h.title)]

    sources: dict[str, int] = {}
    uncovered: list[str] = []
    covered = 0
    for h in eligible:
        src = (
            await db.execute(
                select(HearingMoment.source, func.count())
                .where(HearingMoment.hearing_id == h.id)
                .group_by(HearingMoment.source)
            )
        ).all()
        status = (((h.post_processing_flags or {}).get(FLAG_KEY) or {}).get("moments") or {}).get("status")
        if src:
            covered += 1
            for name, _n in src:
                sources[name] = sources.get(name, 0) + 1
        elif status in TERMINAL:
            covered += 1
            sources[f"core_{status}"] = sources.get(f"core_{status}", 0) + 1
        else:
            uncovered.append(str(h.id))

    detail = {
        "eligible_ids": [str(h.id) for h in eligible],
        "uncovered": uncovered,
        "sources": sources,
        "window_utc": [start.isoformat(), end.isoformat()],
    }
    clean = covered == len(eligible)
    stmt = insert(AiHandoffCheck).values(
        feature=FEATURE, check_date=d, eligible=len(eligible), covered=covered,
        clean=clean, detail=detail,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["feature", "check_date"],
        set_={"eligible": len(eligible), "covered": covered, "clean": clean, "detail": detail,
              "created_at": func.now()},
    )
    await db.execute(stmt)
    log.info("moments hand-off %s: %d/%d covered, clean=%s, sources=%s", d, covered, len(eligible), clean, sources)
    return AiHandoffCheck(feature=FEATURE, check_date=d, eligible=len(eligible), covered=covered,
                          clean=clean, detail=detail)


async def streak(db: AsyncSession) -> dict:
    """Consecutive clean days ending at the latest check, and that check."""
    rows = (
        await db.execute(
            select(AiHandoffCheck)
            .where(AiHandoffCheck.feature == FEATURE)
            .order_by(AiHandoffCheck.check_date.desc())
            .limit(60)
        )
    ).scalars().all()
    n = 0
    prev: date | None = None
    for r in rows:
        if not r.clean or (prev is not None and r.check_date != prev - timedelta(days=1)):
            break
        n += 1
        prev = r.check_date
    latest = rows[0] if rows else None
    return {
        "clean_days": n,
        "latest_date": latest.check_date.isoformat() if latest else None,
        "latest_clean": latest.clean if latest else None,
        "latest_eligible": latest.eligible if latest else None,
        "latest_covered": latest.covered if latest else None,
        "checks": [
            {"date": r.check_date.isoformat(), "eligible": r.eligible, "covered": r.covered,
             "clean": r.clean, "sources": (r.detail or {}).get("sources", {})}
            for r in rows[:14]
        ],
    }


async def run_due_check() -> bool:
    """Run the check for the due day if its row is missing. True if it ran."""
    d = due_check_date()
    async with session_scope() as db:
        have = (
            await db.execute(
                select(exists().where(AiHandoffCheck.feature == FEATURE, AiHandoffCheck.check_date == d))
            )
        ).scalar()
        if have:
            return False
        await run_check(db, d)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Run the daily moments hand-off check for one day.")
    p.add_argument("--date", type=date.fromisoformat, default=None, help="Chicago day (default: the due day)")
    args = p.parse_args()

    async def go() -> dict:
        async with session_scope() as db:
            row = await run_check(db, args.date or due_check_date())
            return {"date": row.check_date.isoformat(), "eligible": row.eligible,
                    "covered": row.covered, "clean": row.clean, "detail": row.detail}

    print(json.dumps(asyncio.run(go()), default=str))


if __name__ == "__main__":
    main()
