"""/internal/stats pipeline health signal: queue counts + oldest age.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")


@pytest.fixture
async def factory():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield async_sessionmaker(eng, expire_on_commit=False)
    finally:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()


@pytest.fixture
async def client(factory):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.auth import require_internal_token
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_internal_token] = lambda: None
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


async def _seed(factory, status, hours_ago, *, tid=None, superseded_by=None):
    from legtrack_media.models import Hearing

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"h-{uuid.uuid4()}",
            ingest_status=status,
            ingest_status_at=datetime.now(UTC) - timedelta(hours=hours_ago),
            assemblyai_transcript_id=tid,
            superseded_by_hearing_id=superseded_by,
        )
        s.add(h)
        await s.commit()
        return h.id


async def test_stats_pipeline_reports_queue_depth_and_oldest_age(client, factory):
    canonical = await _seed(factory, "downloaded", 5, tid="job-1")
    await _seed(factory, "downloaded", 1)
    await _seed(factory, "transcribing", 2)
    await _seed(factory, "matched", 100)
    # A superseded shadow row is never worked, so it must not look like a stall.
    await _seed(factory, "downloaded", 50, superseded_by=canonical)

    body = (await client.get("/internal/stats")).json()
    p = body["pipeline"]
    assert p["downloaded"]["count"] == 2
    assert p["downloaded"]["assemblyai_in_flight"] == 1
    assert 5 * 3600 - 60 <= p["downloaded"]["oldest_age_seconds"] <= 5 * 3600 + 60
    assert p["transcribing"]["count"] == 1
    assert 2 * 3600 - 60 <= p["transcribing"]["oldest_age_seconds"] <= 2 * 3600 + 60
    # Existing keys unchanged.
    assert body["hearings"]["downloaded"] == 3


async def test_stats_pipeline_empty_queues(client):
    p = (await client.get("/internal/stats")).json()["pipeline"]
    assert p["downloaded"] == {"count": 0, "oldest_age_seconds": None, "assemblyai_in_flight": 0}
    assert p["transcribing"] == {"count": 0, "oldest_age_seconds": None}
