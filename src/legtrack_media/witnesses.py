"""Witness capture pass (W2) — SLIQ clerk witness rows → ``hearing_witnesses``.

For a hearing with a ``sliq_content_id``, fetch GetNewData, parse the witness
CHILD agenda nodes (the rows the chapter parse filters out), and upsert them into
``hearing_witnesses`` idempotently (DELETE-then-INSERT for the hearing).

Idempotent + fail-isolated: a SLIQ outage or a hearing without a content id
leaves the table untouched and returns 0 — the rail simply hides itself, and a
later ``run_post_transcription_passes`` re-run re-attempts.
"""

from __future__ import annotations

import logging

import httpx
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from .models import Hearing, HearingWitness
from .sliq import fetch_get_new_data, parse_witnesses

log = logging.getLogger("media.witnesses")


async def capture_witnesses(hearing: Hearing, db: AsyncSession) -> int:
    """Capture SLIQ witness rows for ``hearing`` into ``hearing_witnesses``.

    Returns the number of witness rows written (0 if no content id / no witnesses
    / SLIQ unavailable). Idempotent: re-running yields the same row set. Does NOT
    commit — the caller (orchestrator) owns the transaction boundary.
    """
    content_id = hearing.sliq_content_id
    if not content_id:
        log.info("  witnesses: no sliq_content_id; skipping %s", hearing.id)
        return 0

    try:
        data = await fetch_get_new_data(content_id)
    except (httpx.HTTPError, ValueError) as exc:
        # ValueError covers a non-JSON body. Non-fatal — leave existing rows.
        log.warning("  witnesses: GetNewData fetch failed for %s: %s", content_id, exc)
        return 0

    witnesses = parse_witnesses(data)

    # DELETE-then-INSERT keeps the capture idempotent without disturbing other
    # hearings. If parsing found none, we still clear stale rows for this hearing.
    # Scoped to source='sliq' — operator-tagged witnesses survive re-captures.
    await db.execute(
        delete(HearingWitness)
        .where(HearingWitness.hearing_id == hearing.id)
        .where(HearingWitness.source == "sliq")
    )
    if witnesses:
        await db.execute(
            HearingWitness.__table__.insert(),
            [
                {
                    "hearing_id": hearing.id,
                    "name": w["name"],
                    "title": w["title"],
                    "org": w["org"],
                    "start_seconds": w["start_seconds"],
                    "raw_text": w["raw_text"],
                    "agenda_position": w["agenda_position"],
                }
                for w in witnesses
            ],
        )

    log.info("  witnesses: captured %d for %s", len(witnesses), hearing.id)
    return len(witnesses)
