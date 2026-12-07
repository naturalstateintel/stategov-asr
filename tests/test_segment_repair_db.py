"""Segment boundary repair against a real schema: shadow writes only the flag,
live splits through the shared idx shift, moved pieces stay unnamed, human
verdicts block the hearing, and voice naming skips moved pieces.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from legtrack_media.speakers import segment_repair as sr
from tests.test_segment_repair import hearing as script
from tests.test_word_speakers import W, grid

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")

LEG = uuid.uuid4()
SEG = grid([27 * W, 67 * W], 100 * W + 1)


@pytest.fixture
async def scope(monkeypatch):
    import legtrack_media.models  # noqa: F401
    from legtrack_media.db import Base

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def _scope():
        async with AsyncSession(engine, expire_on_commit=False) as db:
            yield db
            await db.commit()

    monkeypatch.setattr(sr, "session_scope", _scope)
    yield _scope
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


async def _seed(scope, *, manual: bool = False):
    from legtrack_media.models import EntityReviewQueue, Hearing, HearingMoment, TranscriptSegment

    async with scope() as db:
        h = Hearing(arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="transcribing",
                    audio_url="https://example.invalid/a.mp3", post_processing_flags={"sentinel": 1})
        db.add(h)
        await db.flush()
        for s in script():
            db.add(TranscriptSegment(
                hearing_id=h.id, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
                words=s.words, diarization_label=s.diarization_label,
                source_method="manual" if manual and s.idx == 2 else
                ("voice_match" if s.diarization_label == "B" else "unknown"),
                legislator_id=LEG if s.diarization_label == "B" else None,
            ))
        db.add(EntityReviewQueue(hearing_id=h.id, segment_idx=2, raw_token="Act 1", status="pending"))
        db.add(HearingMoment(hearing_id=h.id, idx=0, start_ms=0, end_ms=30_000, seg_start_idx=1,
                             seg_end_idx=1, title="t", quote="q"))
        await db.flush()
        return SimpleNamespace(id=h.id, audio_url=h.audio_url)


async def _rows(scope, model, hid, order):
    async with scope() as db:
        return list((await db.execute(select(model).where(model.hearing_id == hid).order_by(order))).scalars())


async def _flags(scope, hid):
    from legtrack_media.models import Hearing

    async with scope() as db:
        return (await db.get(Hearing, hid)).post_processing_flags


async def test_shadow_writes_only_the_flag(scope):
    from legtrack_media.models import TranscriptSegment

    h = await _seed(scope)
    before = [(s.idx, s.text, s.diarization_label) for s in
              await _rows(scope, TranscriptSegment, h.id, TranscriptSegment.idx)]
    stats = await sr.run_segment_repair(h, "shadow", seg=SEG, embed=False)
    assert stats["status"] == "proposed" and stats["pieces_moved"] == 1 and stats["words_moved"] == 3
    after = [(s.idx, s.text, s.diarization_label) for s in
             await _rows(scope, TranscriptSegment, h.id, TranscriptSegment.idx)]
    assert after == before
    flags = await _flags(scope, h.id)
    assert flags["sentinel"] == 1
    assert flags["segment_repair"]["proposals"][0]["text"] == "w24 w25 w26"


async def test_live_splits_and_leaves_moved_piece_unnamed(scope):
    from legtrack_media.models import (
        EntityReviewQueue,
        HearingMoment,
        TranscriptSegment,
        TranscriptTurn,
    )

    h = await _seed(scope)
    stats = await sr.run_segment_repair(h, "live", seg=SEG, embed=False)
    assert stats["status"] == "applied" and stats["rows_added"] == 1
    segs = await _rows(scope, TranscriptSegment, h.id, TranscriptSegment.idx)
    assert [s.idx for s in segs] == [0, 1, 2, 3]
    piece, rest = segs[1], segs[2]
    assert piece.text == "w24 w25 w26" and piece.diarization_label == "A"
    assert piece.source_method == "unknown" and piece.legislator_id is None
    assert piece.evidence["segment_repair"]["source_idx"] == 1
    assert [w["text"] for w in piece.words] == ["w24", "w25", "w26"]
    assert piece.end_ms == rest.start_ms == round(27 * W * 1000)
    # The rest keeps the original row, label and name.
    assert rest.diarization_label == "B" and rest.legislator_id == LEG
    assert rest.source_method == "voice_match" and rest.text.startswith("w27 ")
    assert segs[3].text.startswith("w67 ")
    # idx references follow the shift; turns were rebuilt.
    erq = await _rows(scope, EntityReviewQueue, h.id, EntityReviewQueue.id)
    assert erq[0].segment_idx == 3
    mom = await _rows(scope, HearingMoment, h.id, HearingMoment.id)
    assert (mom[0].seg_start_idx, mom[0].seg_end_idx) == (1, 2)
    turns = await _rows(scope, TranscriptTurn, h.id, TranscriptTurn.turn_index)
    assert turns and all(s.turn_id is not None for s in segs)

    # Voice naming of label A must skip the moved piece.
    async with scope() as db:
        await db.execute(update(TranscriptSegment).where(
            TranscriptSegment.hearing_id == h.id, TranscriptSegment.diarization_label == "A",
            TranscriptSegment.source_method == "unknown", sr.not_repair_piece(),
        ).values(source_method="voice_match", legislator_id=uuid.uuid4()))
    segs = await _rows(scope, TranscriptSegment, h.id, TranscriptSegment.idx)
    assert segs[0].source_method == "voice_match" and segs[3].source_method == "voice_match"
    assert segs[1].source_method == "unknown" and segs[1].legislator_id is None

    # A second run never stacks repairs.
    again = await sr.run_segment_repair(h, "live", seg=SEG, embed=False)
    assert again["status"] == "skipped" and again["reason"] == "already_repaired"


async def test_human_verdict_skips_the_hearing(scope):
    from legtrack_media.models import TranscriptSegment

    h = await _seed(scope, manual=True)
    stats = await sr.run_segment_repair(h, "live", seg=SEG, embed=False)
    assert stats == {**stats, "status": "skipped", "reason": "human_verdicts"}
    segs = await _rows(scope, TranscriptSegment, h.id, TranscriptSegment.idx)
    assert len(segs) == 3


async def test_confirmation_row_skips_the_hearing(scope):
    from legtrack_media.models import SpeakerConfirmation

    h = await _seed(scope)
    async with scope() as db:
        db.add(SpeakerConfirmation(hearing_id=h.id, diarization_label="B", action="rematch",
                                   legislator_id=LEG, acted_by="auto-rematch"))
    stats = await sr.run_segment_repair(h, "shadow", seg=SEG, embed=False)
    assert stats["status"] == "proposed"  # the automated re-match log is not a human verdict
    async with scope() as db:
        db.add(SpeakerConfirmation(hearing_id=h.id, diarization_label="B", action="approve",
                                   legislator_id=LEG, acted_by="t@test"))
    stats = await sr.run_segment_repair(h, "shadow", seg=SEG, embed=False)
    assert stats["reason"] == "human_confirmations"
