"""DB-integration tests for `rematch_pending` — the unsupervised trickle-loop
apply path (audit row + human-work guards).

Needs a real Postgres (JSONB columns + the speaker_confirmations action CHECK).
SKIPPED unless ``MEDIA_TEST_DATABASE_URL`` is set. Schema is built from ORM
metadata; ``session_scope`` (which rematch_pending uses) is repointed at the
test engine for the duration of each test.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

LEG_A = uuid.uuid4()
LEG_B = uuid.uuid4()
PROFILE_A = uuid.uuid4()
PROFILE_B = uuid.uuid4()


def _vec(*nonzero):
    """A clean EMBEDDING_DIM-length vector (rest zero) — coerce_vectors drops
    anything not exactly EMBEDDING_DIM."""
    from legtrack_media.speakers.embeddings import EMBEDDING_DIM

    v = [0.0] * EMBEDDING_DIM
    for i, x in enumerate(nonzero):
        v[i] = float(x)
    return v


@pytest.fixture
async def factory(monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.db as db_mod
    from legtrack_media.config import get_settings

    # These tests cover the v1 write path, which is off by default since TAL-37.
    monkeypatch.setenv("V1_WRITE_NAMES", "1")
    get_settings.cache_clear()
    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    fac = async_sessionmaker(eng, expire_on_commit=False)

    # Repoint session_scope() (used directly by rematch_pending) at the test DB.
    prev_engine, prev_maker = db_mod._engine, db_mod._sessionmaker
    db_mod._engine, db_mod._sessionmaker = eng, fac
    try:
        yield fac
    finally:
        get_settings.cache_clear()
        db_mod._engine, db_mod._sessionmaker = prev_engine, prev_maker
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()


async def _seed_label(
    fac,
    *,
    label="SPK_04",
    seg_methods=("unknown", "unknown"),
    embeddings,
    with_profiles=True,
    rejected=None,
):
    from legtrack_media.models import (
        Hearing,
        SpeakerReviewQueue,
        TranscriptSegment,
        VoiceProfile,
    )

    async with fac() as s:
        h = Hearing(arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="matched")
        s.add(h)
        await s.flush()
        if with_profiles:
            s.add(VoiceProfile(id=PROFILE_A, speaker_kind="legislator",
                               legislator_id=LEG_A, centroid=_vec(1.0, 0.0), sample_count=5,
                               identity_verified_at=datetime.now(timezone.utc)))
            s.add(VoiceProfile(id=PROFILE_B, speaker_kind="legislator",
                               legislator_id=LEG_B, centroid=_vec(0.0, 1.0), sample_count=5,
                               identity_verified_at=datetime.now(timezone.utc)))
        for i, m in enumerate(seg_methods):
            s.add(TranscriptSegment(
                hearing_id=h.id, idx=i, start_ms=i * 1000, end_ms=i * 1000 + 900,
                text=f"seg {i}", diarization_label=label, source_method=m,
            ))
        item = SpeakerReviewQueue(
            hearing_id=h.id, diarization_label=label,
            embeddings=embeddings, candidates=[], status="pending",
            rejected_profile_ids=[str(r) for r in (rejected or [])],
        )
        s.add(item)
        await s.flush()
        await s.commit()
        return h.id, item.id


async def test_apply_attributes_and_writes_audit_row(factory):
    from sqlalchemy import select

    from legtrack_media.models import (
        SpeakerConfirmation,
        SpeakerReviewQueue,
        TranscriptSegment,
    )
    from legtrack_media.rematch import rematch_pending

    hid, item_id = await _seed_label(factory, embeddings=[_vec(1.0, 0.0), _vec(0.98, 0.02)])
    stats = await rematch_pending(dry_run=False, margin=0.0)
    assert stats["resolved"] == 1

    async with factory() as s:
        segs = (
            await s.execute(select(TranscriptSegment).where(TranscriptSegment.hearing_id == hid))
        ).scalars().all()
        assert segs
        assert all(seg.source_method == "voice_match" and seg.legislator_id == LEG_A for seg in segs)

        row = (
            await s.execute(select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id))
        ).scalar_one()
        assert row.status == "resolved"
        assert row.resolved_by == "auto-rematch"

        confs = (
            await s.execute(select(SpeakerConfirmation).where(SpeakerConfirmation.action == "rematch"))
        ).scalars().all()
        assert len(confs) == 1
        c = confs[0]
        assert c.legislator_id == LEG_A
        assert c.acted_by == "auto-rematch"
        assert c.diarization_label == "SPK_04"
        assert c.detail["voice_profile_id"] == str(PROFILE_A)
        assert "similarity" in c.detail


async def test_skips_contested_label(factory):
    # A human marked one segment 'mixed' but the row stayed pending (mark-mixed
    # only resolves when EVERY segment is non-unknown). The unsupervised loop
    # must touch NOTHING under this label and write no audit row.
    from sqlalchemy import select

    from legtrack_media.models import (
        SpeakerConfirmation,
        SpeakerReviewQueue,
        TranscriptSegment,
    )
    from legtrack_media.rematch import rematch_pending

    hid, item_id = await _seed_label(
        factory, seg_methods=("mixed", "unknown"), embeddings=[_vec(1.0, 0.0)]
    )
    stats = await rematch_pending(dry_run=False, margin=0.0)
    assert stats["resolved"] == 0
    assert stats["skipped"] == 1  # contested label left for human review

    async with factory() as s:
        methods = sorted(
            m for (m,) in (
                await s.execute(
                    select(TranscriptSegment.source_method).where(TranscriptSegment.hearing_id == hid)
                )
            ).all()
        )
        assert methods == ["mixed", "unknown"]  # untouched

        row = (
            await s.execute(select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id))
        ).scalar_one()
        assert row.status == "pending"

        confs = (await s.execute(select(SpeakerConfirmation))).scalars().all()
        assert confs == []


async def test_rejected_profile_is_not_attributed(factory):
    # The operator already clicked 'No' on profile A for this label — even though
    # the audio matches A, the negative filter must keep it from auto-attributing.
    from sqlalchemy import select

    from legtrack_media.models import SpeakerReviewQueue, TranscriptSegment
    from legtrack_media.rematch import rematch_pending

    hid, item_id = await _seed_label(
        factory, embeddings=[_vec(1.0, 0.0)], rejected=[PROFILE_A]
    )
    stats = await rematch_pending(dry_run=False, margin=0.0)
    assert stats["resolved"] == 0

    async with factory() as s:
        segs = (
            await s.execute(select(TranscriptSegment).where(TranscriptSegment.hearing_id == hid))
        ).scalars().all()
        assert all(seg.source_method == "unknown" for seg in segs)
        row = (
            await s.execute(select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id))
        ).scalar_one()
        assert row.status == "pending"


async def test_dry_run_reports_contested(factory):
    from legtrack_media.rematch import rematch_pending

    await _seed_label(factory, seg_methods=("mixed", "unknown"), embeddings=[_vec(1.0, 0.0)])
    stats = await rematch_pending(dry_run=True, margin=0.0)
    assert stats["would_resolve"] == 0
    assert stats["contested"] == 1


async def test_dry_run_writes_nothing(factory):
    from sqlalchemy import select

    from legtrack_media.models import (
        SpeakerConfirmation,
        SpeakerReviewQueue,
        TranscriptSegment,
    )
    from legtrack_media.rematch import rematch_pending

    hid, item_id = await _seed_label(factory, embeddings=[_vec(1.0, 0.0)])
    stats = await rematch_pending(dry_run=True, margin=0.0)
    assert stats["would_resolve"] == 1

    async with factory() as s:
        segs = (
            await s.execute(select(TranscriptSegment).where(TranscriptSegment.hearing_id == hid))
        ).scalars().all()
        assert all(seg.source_method == "unknown" for seg in segs)
        row = (
            await s.execute(select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id))
        ).scalar_one()
        assert row.status == "pending"
        assert (await s.execute(select(SpeakerConfirmation))).scalars().all() == []


@pytest.mark.parametrize("trust_state", ["unverified", "quarantined"])
async def test_untrusted_profiles_fail_closed_in_real_db(factory, trust_state):
    """Trust gates must filter SQL rows, not only mocked query objects."""
    from sqlalchemy import select, update
    from legtrack_media.models import VoiceProfile, TranscriptSegment, SpeakerReviewQueue, SpeakerConfirmation
    from legtrack_media.rematch import rematch_pending
    from legtrack_media.worker import load_voice_profiles

    hid, item_id = await _seed_label(factory, embeddings=[_vec(1.0, 0.0)])
    async with factory() as s:
        values = ({"identity_verified_at": None} if trust_state == "unverified"
                  else {"quarantined_at": datetime.now(timezone.utc)})
        await s.execute(update(VoiceProfile).values(**values))
        await s.commit()
        assert await load_voice_profiles(s) == []
    stats = await rematch_pending(dry_run=False, margin=0.0)
    assert stats["resolved"] == 0
    async with factory() as s:
        segs = (await s.execute(select(TranscriptSegment).where(TranscriptSegment.hearing_id == hid))).scalars().all()
        assert all(seg.source_method == "unknown" and seg.legislator_id is None for seg in segs)
        row = await s.get(SpeakerReviewQueue, item_id)
        assert row.status == "pending"
        assert (await s.execute(select(SpeakerConfirmation))).scalars().all() == []


async def test_v1_write_names_off_resolves_nothing(factory, monkeypatch):
    """TAL-37: with V1_WRITE_NAMES off the trickle re-match writes no name, keeps
    the queue row pending and writes no audit row, even on a clean hit."""
    from sqlalchemy import func, select

    from legtrack_media.config import get_settings
    from legtrack_media.models import (
        SpeakerConfirmation,
        SpeakerReviewQueue,
        TranscriptSegment,
    )
    from legtrack_media.rematch import rematch_pending

    monkeypatch.setenv("V1_WRITE_NAMES", "0")
    get_settings.cache_clear()
    hid, item_id = await _seed_label(factory, embeddings=[_vec(1.0, 0.0), _vec(0.98, 0.02)])
    stats = await rematch_pending(dry_run=False, margin=0.0)
    assert stats["resolved"] == 0
    assert stats["hits"] == 1
    assert stats["v1_write_names"] is False
    async with factory() as s:
        methods = (
            await s.execute(
                select(TranscriptSegment.source_method).where(TranscriptSegment.hearing_id == hid)
            )
        ).scalars().all()
        assert set(methods) == {"unknown"}
        row = await s.get(SpeakerReviewQueue, item_id)
        assert row.status == "pending"
        audits = (
            await s.execute(select(func.count()).select_from(SpeakerConfirmation))
        ).scalar_one()
        assert audits == 0
