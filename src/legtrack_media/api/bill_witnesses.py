"""Bill-scoped, verified external speakers for the platform stakeholder matcher."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import require_internal_token
from ..db import get_session
from ..dedup import replay_start_ms
from ..speakers.published import BULK_SOURCE, VERIFIED_METHOD

router = APIRouter(dependencies=[Depends(require_internal_token)])


class WitnessQuery(BaseModel):
    bill_number: str
    meeting_ids: list[UUID]


class BillWitness(BaseModel):
    meeting_id: UUID
    name: str


@router.post("/bill-witnesses")
async def bill_witnesses(
    body: WitnessQuery, db: Annotated[AsyncSession, Depends(get_session)]
) -> list[BillWitness]:
    # Compute each chapter's end BEFORE filtering by bill. Otherwise a witness
    # on the next agenda item would be attributed to the preceding bill.
    rows = await db.execute(
        text("""
        WITH meetings AS (
            SELECT id, platform_scheduled_meeting_id, duration_ms, post_processing_flags
            FROM hearings
            WHERE platform_scheduled_meeting_id = ANY(CAST(:meetings AS uuid[]))
              AND jurisdiction = 'AR' AND superseded_by_hearing_id IS NULL
              AND NOT (post_processing_flags ? 'live_provisional')
        ), chapters AS (
            SELECT c.hearing_id, c.bill, c.offset_s * 1000 AS start_ms,
                   lead(c.offset_s * 1000) OVER
                       (PARTITION BY c.hearing_id ORDER BY c.offset_s, c.idx) AS end_ms
            FROM hearing_chapters c JOIN meetings h ON h.id = c.hearing_id
        )
        SELECT h.platform_scheduled_meeting_id AS meeting_id, e.display_name,
               min(ts.start_ms) AS first_ms, h.duration_ms, h.post_processing_flags
        FROM meetings h
        JOIN transcript_segments ts ON ts.hearing_id = h.id
        JOIN external_speakers e ON e.id = ts.external_speaker_id
        WHERE ts.source_method IN (:verified, 'verified_auto') AND ts.legislator_id IS NULL
          AND (EXISTS (
              SELECT 1 FROM chapters c WHERE c.hearing_id = h.id AND c.bill = :bill
                AND ts.start_ms >= c.start_ms AND (c.end_ms IS NULL OR ts.end_ms <= c.end_ms)
          ) OR EXISTS (
              SELECT 1 FROM hearing_moments m WHERE m.hearing_id = h.id AND m.bill = :bill
                AND m.kind = 'testimony' AND m.source = 'core'
                AND m.external_speaker_id = ts.external_speaker_id
                AND ts.idx BETWEEN m.seg_start_idx AND m.seg_end_idx
          ))
          AND (ts.source_method = 'verified_auto' OR NOT EXISTS (
            SELECT 1 FROM speaker_confirmations sc WHERE sc.hearing_id = ts.hearing_id
                AND sc.diarization_label = ts.diarization_label AND sc.detail->>'source' = :bulk
          ))
        GROUP BY h.platform_scheduled_meeting_id, h.duration_ms, h.post_processing_flags, e.display_name
    """),
        {
            "meetings": body.meeting_ids,
            "bill": body.bill_number,
            "verified": VERIFIED_METHOD,
            "bulk": BULK_SOURCE,
        },
    )
    matches = []
    for row in rows:
        replay = replay_start_ms(row.duration_ms, row.post_processing_flags)
        if row.display_name.strip() and (replay is None or row.first_ms < replay):
            matches.append(BillWitness(meeting_id=row.meeting_id, name=row.display_name))
    return matches
