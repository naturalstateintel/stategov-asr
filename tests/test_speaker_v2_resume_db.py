"""Speaker-naming resume sweep: which matched hearings count as unfinished
(speakers/v2/resume.py) and how many tries each transcript gets.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres), as in
test_segment_split_db.py.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

WRITTEN = datetime(2026, 10, 26, 12, 0, tzinfo=UTC)


@pytest.fixture
async def engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


async def _hearing(db, *, status="matched", flags=None, written=WRITTEN, segments=True):
    from legtrack_media.models import Hearing, TranscriptSegment

    h = Hearing(id=uuid.uuid4(), ingest_status=status, post_processing_flags=flags or {})
    db.add(h)
    await db.flush()
    if segments:
        for i in range(2):
            db.add(TranscriptSegment(hearing_id=h.id, idx=i, start_ms=i * 1000, end_ms=i * 1000 + 900,
                                     text="x", diarization_label="A", created_at=written + timedelta(seconds=i)))
        await db.flush()
    return h.id


def _v2(run_at, mode="live"):
    return {"speaker_v2": {"mode": mode, "run_at": run_at.isoformat()}}


async def test_finds_only_matched_hearings_without_a_finished_run(engine):
    from sqlalchemy.ext.asyncio import AsyncSession

    from legtrack_media.speakers.v2.resume import find_unfinished

    async with AsyncSession(engine) as db:
        never = await _hearing(db)
        cut_off = await _hearing(db, flags=_v2(WRITTEN - timedelta(hours=1)))
        shadow_only = await _hearing(db, flags=_v2(WRITTEN + timedelta(hours=1), mode="shadow"))
        done = await _hearing(db, flags=_v2(WRITTEN + timedelta(minutes=5)))
        await _hearing(db, status="transcribing")
        await _hearing(db, written=datetime(2026, 6, 1, tzinfo=UTC))
        await _hearing(db, segments=False)
        await db.commit()

        found = await find_unfinished(db, "live", date(2026, 10, 19))

    ids = {f[0] for f in found}
    assert ids == {never, cut_off, shadow_only}
    assert done not in ids
    assert all(f[1] == WRITTEN and f[2] == 0 for f in found)


async def test_tries_count_per_transcript(engine):
    from sqlalchemy.ext.asyncio import AsyncSession

    from legtrack_media.speakers.v2.resume import find_unfinished, record_try

    async with AsyncSession(engine) as db:
        hid = await _hearing(db, flags={"keep": 1})
        await db.commit()
        await record_try(db, hid, WRITTEN, 2)
        await db.commit()
        assert [(f[0], f[2]) for f in await find_unfinished(db, "live", date(2026, 10, 19))] == [(hid, 2)]

        # A newer transcript starts over at zero tries.
        await record_try(db, hid, WRITTEN - timedelta(days=1), 2)
        await db.commit()
        assert [f[2] for f in await find_unfinished(db, "live", date(2026, 10, 19))] == [0]

        from legtrack_media.models import Hearing
        flags = (await db.get(Hearing, hid, populate_existing=True)).post_processing_flags
        assert flags["keep"] == 1  # other flags survive the merge


async def test_a_try_cut_off_by_a_redeploy_is_given_back(engine, monkeypatch):
    from sqlalchemy.ext.asyncio import AsyncSession

    from legtrack_media.speakers.v2 import resume

    async with AsyncSession(engine) as db:
        hid = await _hearing(db)
        await db.commit()
        monkeypatch.setenv("RAILWAY_DEPLOYMENT_ID", "deploy-a")
        await resume.record_try(db, hid, WRITTEN, 1)
        await resume.record_try(db, hid, WRITTEN, 2)
        await db.commit()
        # Same deployment: a crash, so both tries count.
        assert [f[2] for f in await resume.find_unfinished(db, "live", date(2026, 10, 19))] == [2]
        # A new deployment: the last try was cut off by the redeploy.
        monkeypatch.setenv("RAILWAY_DEPLOYMENT_ID", "deploy-b")
        assert [f[2] for f in await resume.find_unfinished(db, "live", date(2026, 10, 19))] == [1]

        # Every start counts toward MAX_ATTEMPTS, so redeploys cannot loop forever.
        for n in range(resume.MAX_ATTEMPTS - 2):
            monkeypatch.setenv("RAILWAY_DEPLOYMENT_ID", f"deploy-{n}")
            await resume.record_try(db, hid, WRITTEN, 2)
        await db.commit()
        monkeypatch.setenv("RAILWAY_DEPLOYMENT_ID", "deploy-last")
        assert [f[2] for f in await resume.find_unfinished(db, "live", date(2026, 10, 19))] == [resume.MAX_TRIES]
