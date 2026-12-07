"""DB-integration test for the retired legacy recap (summary) fields.

The legacy uncited recap is no longer served (specs/core-ai-content.md): the
admin write still stores it (the legacy job may still post), but every read
returns null summary fields and has_summary=false, even with
?include_summary=true. Cited recaps are served by GET /hearings/{id}/recap
(tests/test_ai_content_db.py).

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_hearing_summary_db.py
"""

from __future__ import annotations

import os
import uuid

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

ADMIN = "/api/modules/media/admin"
PUBLIC = "/api/modules/media"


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


@pytest.fixture
async def client(engine):
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from legtrack_media.auth import require_admin
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_admin] = lambda: "test@admin"

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


async def _seed_hearing(factory):
    """A minimal AR hearing with one transcript segment (so it shows in the
    AR-default list) and no summary yet."""
    from legtrack_media.models import Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            ingest_status="matched",
            jurisdiction="AR",
            title="Test Committee",
        )
        s.add(h)
        await s.flush()
        s.add(
            TranscriptSegment(
                hearing_id=h.id, idx=0, diarization_label="A",
                start_ms=0, end_ms=8_000, text="hello", source_method="unknown",
            )
        )
        await s.commit()
        return h.id


async def test_legacy_summary_stored_but_never_served(client):
    from legtrack_media.models import Hearing

    c, factory = client
    hid = await _seed_hearing(factory)
    recap = "The committee debated HB 1001 and advanced it on a voice vote."

    w = await c.post(
        f"{ADMIN}/hearings/{hid}/summary",
        json={"summary_text": recap, "model": "claude-3.5-sonnet"},
    )
    assert w.status_code == 200, w.text
    assert w.json() == {"ok": True, "hearing_id": str(hid)}
    async with factory() as s:
        assert (await s.get(Hearing, hid)).summary_text == recap

    tx = (await c.get(f"{PUBLIC}/hearings/{hid}/transcript")).json()
    assert tx["summary"] is None
    assert tx["summary_model"] is None
    assert tx["summary_generated_at"] is None

    for params in ({}, {"include_summary": "true"}):
        lst = (await c.get(f"{PUBLIC}/hearings", params=params)).json()
        item = next(h for h in lst["hearings"] if h["hearing_id"] == str(hid))
        assert item["has_summary"] is False
        assert item["summary"] is None
        assert item["summary_model"] is None
        assert item["has_recap"] is False


async def test_summary_unknown_hearing_404(client):
    c, _ = client
    w = await c.post(
        f"{ADMIN}/hearings/{uuid.uuid4()}/summary",
        json={"summary_text": "x"},
    )
    assert w.status_code == 404, w.text
