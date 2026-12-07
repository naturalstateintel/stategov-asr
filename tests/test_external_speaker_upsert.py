"""External speaker upsert under concurrency: two writers (backfill lanes, or the
worker and a backfill) naming the same new person both get the one row."""
from __future__ import annotations

import asyncio
import os

import pytest

from legtrack_media.speakers.evidence.injection import _upsert_external_speaker

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")


@pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")
async def test_concurrent_upserts_of_one_name_share_the_row():
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from legtrack_media.db import Base
    from legtrack_media.models import ExternalSpeaker

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        async with AsyncSession(engine) as a, AsyncSession(engine) as b:
            first = await _upsert_external_speaker(a, "Jennifer Rook", created_by="speaker_v2")
            # b's insert waits on a's uncommitted row, then finds it once a commits
            second = asyncio.create_task(_upsert_external_speaker(b, "jennifer  rook ", created_by="speaker_v2"))
            await asyncio.sleep(0.3)
            assert not second.done()
            await a.commit()
            assert await second == first
            await b.commit()
        async with AsyncSession(engine) as db:
            assert await _upsert_external_speaker(db, "Jennifer Rook") == first  # existing row
            n = (await db.execute(select(func.count()).select_from(ExternalSpeaker))).scalar_one()
            assert n == 1
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()
