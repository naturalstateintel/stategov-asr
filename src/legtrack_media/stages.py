"""Post-meeting pipeline stage events and their latency (W106B spec section 4.0).

Every hop between gavel-out and a clip-ready hearing used to be a poll loop
with no timestamp of its own (`hearings.ingest_status_at` is stamped at insert
only), so nobody could say where the 45-110 minutes went. Each stage now
writes one `hearing_stage_events` row the first time a hearing reaches it:

    live_ended        the live module heard the gavel (VPS downloader posts it)
    vod_final         SLIQ finalized the recording (VPS downloader)
    downloaded        the MP4 is local on the VPS (VPS downloader)
    ready             /internal/hearings/ready accepted the Bunny URLs
    transcript_ready  transcript segments landed (AssemblyAI or live handoff)
    matched           voice matching finished
    speaker_v2_done   speaker ID v2 named the hearing
    moments_done      the AI moments pass stored (or gated out) its moments
    clip_snapshot     the-clip-api's catalog included the hearing

`record` is insert-or-ignore, so the first arrival is kept and a re-run is
free. `record_safe` opens its own session and never raises: a stage write must
never fail the pipeline step it measures.

`latency_stats` gives p50/p90 per stage two ways: from the hearing's anchor
(its `live_ended` when the live module heard it, else its earliest stage) and
from the stage before it in pipeline order.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .models import HEARING_STAGES

log = logging.getLogger("media.stages")

STAGE_ORDER = {s: i for i, s in enumerate(HEARING_STAGES)}


class UnknownStageError(ValueError):
    pass


async def record(
    db: AsyncSession,
    hearing_id: uuid.UUID,
    stage: str,
    *,
    at: datetime | None = None,
    detail: dict[str, Any] | None = None,
) -> bool:
    """Write the stage's first arrival. True when this call wrote it."""
    if stage not in STAGE_ORDER:
        raise UnknownStageError(stage)
    row = (
        await db.execute(
            text(
                """
                INSERT INTO hearing_stage_events (id, hearing_id, stage, at, detail)
                SELECT :id, h.id, :stage, COALESCE(CAST(:at AS timestamptz), now()),
                       CAST(:detail AS jsonb)
                FROM hearings h WHERE h.id = :hid
                ON CONFLICT (hearing_id, stage) DO NOTHING
                RETURNING id
                """
            ),
            {
                "id": uuid.uuid4(),
                "hid": hearing_id,
                "stage": stage,
                "at": at,
                "detail": json.dumps(detail) if detail else None,
            },
        )
    ).first()
    return row is not None


async def record_safe(
    hearing_id: uuid.UUID,
    stage: str,
    *,
    at: datetime | None = None,
    detail: dict[str, Any] | None = None,
) -> bool:
    """`record` in its own transaction; logs and returns False on any error."""
    from .db import session_scope

    try:
        async with session_scope() as db:
            return await record(db, hearing_id, stage, at=at, detail=detail)
    except Exception:
        log.exception("stage write failed: %s %s", hearing_id, stage)
        return False


async def for_hearing(db: AsyncSession, hearing_id: uuid.UUID) -> list[dict[str, Any]]:
    rows = (
        await db.execute(
            text(
                "SELECT stage, at, detail FROM hearing_stage_events WHERE hearing_id = :hid "
                "ORDER BY at, stage"
            ),
            {"hid": hearing_id},
        )
    ).all()
    out = [{"stage": s, "at": at, "detail": d} for s, at, d in rows]
    out.sort(key=lambda r: (r["at"], STAGE_ORDER.get(r["stage"], 99)))
    return out


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (Postgres percentile_cont), q in [0, 1]."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


@dataclass
class StageLatency:
    stage: str
    hearings: int
    since_anchor_p50_s: float | None
    since_anchor_p90_s: float | None
    from_previous_p50_s: float | None
    from_previous_p90_s: float | None

    def as_dict(self) -> dict[str, Any]:
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def compute_latency(events: dict[Any, dict[str, datetime]]) -> list[StageLatency]:
    """Per-stage p50/p90 in seconds from {hearing: {stage: at}}."""
    since_anchor: dict[str, list[float]] = {s: [] for s in HEARING_STAGES}
    from_prev: dict[str, list[float]] = {s: [] for s in HEARING_STAGES}
    for by_stage in events.values():
        if not by_stage:
            continue
        anchor = by_stage.get("live_ended") or min(by_stage.values())
        for stage, at in by_stage.items():
            if stage not in since_anchor:
                continue
            since_anchor[stage].append(max(0.0, (at - anchor).total_seconds()))
            earlier = [
                by_stage[s]
                for s in HEARING_STAGES[: STAGE_ORDER[stage]]
                if s in by_stage and by_stage[s] <= at
            ]
            if earlier:
                from_prev[stage].append((at - max(earlier)).total_seconds())
    return [
        StageLatency(
            stage=s,
            hearings=len(since_anchor[s]),
            since_anchor_p50_s=percentile(since_anchor[s], 0.5),
            since_anchor_p90_s=percentile(since_anchor[s], 0.9),
            from_previous_p50_s=percentile(from_prev[s], 0.5),
            from_previous_p90_s=percentile(from_prev[s], 0.9),
        )
        for s in HEARING_STAGES
    ]


async def latency_stats(
    db: AsyncSession, days: int = 7, now: datetime | None = None
) -> dict[str, Any]:
    """p50/p90 per stage over hearings with any stage in the last `days` days."""
    now = now or datetime.now(UTC)
    since = now - timedelta(days=days)
    rows = (
        await db.execute(
            text(
                """
                SELECT e.hearing_id, e.stage, e.at
                FROM hearing_stage_events e
                WHERE e.hearing_id IN (
                    SELECT DISTINCT hearing_id FROM hearing_stage_events WHERE at >= :since
                )
                """
            ),
            {"since": since},
        )
    ).all()
    events: dict[Any, dict[str, datetime]] = {}
    for hid, stage, at in rows:
        events.setdefault(hid, {})[stage] = at
    return {
        "window_days": days,
        "since": since.isoformat(),
        "hearings": len(events),
        "anchor": "live_ended when heard live, else the hearing's earliest stage",
        "stages": [s.as_dict() for s in compute_latency(events)],
    }
