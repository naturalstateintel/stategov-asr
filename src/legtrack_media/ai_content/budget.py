"""The weekly budget shared by hearing recaps and moments.

specs/core-ai-content.md rules 6 and 7: $2 a week between sessions, $8 a week
while any session is meeting, switched automatically on platform-api's
session calendar. The week starts Monday 00:00 America/Chicago. Every model
call is recorded in `ai_spend` with OpenRouter's reported cost; a call is only
made when its upper-bound estimate still fits under the budget, so the pass
stops cleanly at the line instead of crossing it.

When the calendar cannot be read, the interim (smaller) budget applies.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import AiSpend

log = logging.getLogger(__name__)

FEATURE = "hearing_recaps"
CHICAGO = ZoneInfo("America/Chicago")
NEAR_FRACTION = 0.8
CALENDAR_TTL_S = 3600.0

_calendar_cache: tuple[float, bool | None] | None = None


def week_start(now: datetime | None = None) -> datetime:
    """Monday 00:00 America/Chicago for the week containing `now`, in UTC."""
    local = (now or datetime.now(UTC)).astimezone(CHICAGO)
    monday = (local - timedelta(days=local.weekday())).date()
    return datetime(monday.year, monday.month, monday.day, tzinfo=CHICAGO).astimezone(UTC)


async def in_session(jurisdiction: str = "AR") -> bool | None:
    """True/False from platform-api's /api/sessions/calendar; None when it
    cannot be read. Cached for an hour."""
    global _calendar_cache
    now = time.monotonic()
    if _calendar_cache is not None and now - _calendar_cache[0] < CALENDAR_TTL_S:
        return _calendar_cache[1]
    value: bool | None
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{get_settings().platform_api_base.rstrip('/')}/api/sessions/calendar",
                params={"jurisdiction": jurisdiction},
            )
        resp.raise_for_status()
        value = bool(resp.json().get("in_session"))
    except Exception:
        log.warning("ai budget: session calendar unavailable, using the interim budget", exc_info=True)
        value = None
    _calendar_cache = (now, value)
    return value


@dataclass
class BudgetState:
    season: str  # 'session' | 'interim' | 'interim_fallback'
    limit_usd: float
    spent_usd: float
    week_start: datetime

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.spent_usd)

    @property
    def status(self) -> str:
        if self.spent_usd >= self.limit_usd:
            return "exhausted"
        if self.spent_usd >= NEAR_FRACTION * self.limit_usd:
            return "near"
        return "ok"

    def can_spend(self, estimate_usd: float, share: float = 1.0) -> bool:
        return self.spent_usd + estimate_usd <= self.limit_usd * share

    def as_dict(self) -> dict:
        return {
            "feature": FEATURE,
            "season": self.season,
            "limit_usd": round(self.limit_usd, 2),
            "spent_usd": round(self.spent_usd, 4),
            "remaining_usd": round(self.remaining_usd, 4),
            "status": self.status,
            "week_start": self.week_start.isoformat(),
        }


def limit_for(session: bool | None) -> tuple[str, float]:
    s = get_settings()
    if session is True:
        return "session", s.hearing_recaps_budget_session_usd
    if session is False:
        return "interim", s.hearing_recaps_budget_interim_usd
    return "interim_fallback", s.hearing_recaps_budget_interim_usd


async def spent_since(db: AsyncSession, since: datetime) -> float:
    total = (
        await db.execute(
            select(func.coalesce(func.sum(AiSpend.cost_usd), 0)).where(
                AiSpend.feature == FEATURE, AiSpend.created_at >= since
            )
        )
    ).scalar_one()
    return float(total)


async def load_state(db: AsyncSession, session: bool | None = None, *, check_calendar: bool = True) -> BudgetState:
    if session is None and check_calendar:
        session = await in_session()
    season, limit = limit_for(session)
    start = week_start()
    return BudgetState(season=season, limit_usd=limit, spent_usd=await spent_since(db, start), week_start=start)


async def record(
    db: AsyncSession,
    *,
    task: str,
    model: str,
    hearing_id: uuid.UUID | None,
    cost_usd: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> None:
    db.add(AiSpend(
        feature=FEATURE, task=task, model=model, hearing_id=hearing_id, cost_usd=cost_usd,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
    ))
    await db.flush()
