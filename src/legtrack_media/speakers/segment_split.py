"""Shared idx bookkeeping for splitting one transcript segment into several.

Used by the admin sub-segment split (api/admin.py) and the automated boundary
repair (speakers/segment_repair.py). Neither commits; the caller owns the
transaction.
"""
from __future__ import annotations

import uuid

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import (
    EntityReviewQueue,
    HearingMoment,
    SpeakerV2Turn,
    TranscriptSegment,
    VoiceEnrollmentClip,
)


async def shift_segments_after(
    db: AsyncSession, hearing_id: uuid.UUID, after_idx: int, n: int = 1
) -> None:
    """Move every segment after `after_idx` up `n` idx slots, opening
    after_idx+1 .. after_idx+n for new rows, and keep idx references in step.

    Two steps via negative space so the (hearing_id, idx) unique index never
    sees a collision mid-update. A moment that ends on the split segment now
    ends on its last piece.
    """
    if n <= 0:
        return
    await db.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.idx > after_idx)
        .values(idx=-(TranscriptSegment.idx + n))
    )
    await db.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.idx < 0)
        .values(idx=-TranscriptSegment.idx)
    )
    # idx references without unique constraints shift in one step.
    await db.execute(
        update(EntityReviewQueue)
        .where(EntityReviewQueue.hearing_id == hearing_id, EntityReviewQueue.segment_idx > after_idx)
        .values(segment_idx=EntityReviewQueue.segment_idx + n)
    )
    await db.execute(
        update(VoiceEnrollmentClip)
        .where(VoiceEnrollmentClip.hearing_id == hearing_id, VoiceEnrollmentClip.segment_idx > after_idx)
        .values(segment_idx=VoiceEnrollmentClip.segment_idx + n)
    )
    await db.execute(
        update(HearingMoment)
        .where(HearingMoment.hearing_id == hearing_id, HearingMoment.seg_start_idx > after_idx)
        .values(seg_start_idx=HearingMoment.seg_start_idx + n)
    )
    await db.execute(
        update(HearingMoment)
        .where(HearingMoment.hearing_id == hearing_id, HearingMoment.seg_end_idx >= after_idx)
        .values(seg_end_idx=HearingMoment.seg_end_idx + n)
    )
    # speaker_v2_turns is unique on (hearing_id, segment_idx): negative space too.
    await db.execute(
        update(SpeakerV2Turn)
        .where(SpeakerV2Turn.hearing_id == hearing_id, SpeakerV2Turn.segment_idx > after_idx)
        .values(segment_idx=-(SpeakerV2Turn.segment_idx + n))
    )
    await db.execute(
        update(SpeakerV2Turn)
        .where(SpeakerV2Turn.hearing_id == hearing_id, SpeakerV2Turn.segment_idx < 0)
        .values(segment_idx=-SpeakerV2Turn.segment_idx)
    )
