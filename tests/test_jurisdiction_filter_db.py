"""DB-integration tests for the AR/MS jurisdiction filter on the cluster-review
admin endpoints. SKIPPED unless ``MEDIA_TEST_DATABASE_URL`` is set. To run:

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_jurisdiction_filter_db.py

Covers:
  * GET /hearings/pending?jurisdiction=... scopes the list by state, and each
    PendingHearingOut row carries its jurisdiction (drives the UI badge).
  * GET /search?jurisdiction=... offers only that state's legislators — an MS
    hearing never surfaces an AR legislator.
"""

from __future__ import annotations

import os
import uuid

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

BASE = "/api/modules/media/admin"


@pytest.fixture
async def engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    import legtrack_media.models  # noqa: F401 — register all tables on Base.metadata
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


async def _seed_pending_hearing(factory, *, jurisdiction, title):
    """One hearing in the given jurisdiction with a single pending review item."""
    from legtrack_media.models import Hearing, SpeakerReviewQueue

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            title=title,
            ingest_status="matched",
            jurisdiction=jurisdiction,
        )
        s.add(h)
        await s.flush()
        s.add(
            SpeakerReviewQueue(
                hearing_id=h.id,
                diarization_label="SPK_01",
                embeddings=None,
                candidates=[],
                status="pending",
            )
        )
        await s.commit()
        return h.id


# --- pending-hearings list filter --------------------------------------------


async def test_pending_list_unfiltered_spans_states(client):
    c, factory = client
    await _seed_pending_hearing(factory, jurisdiction="AR", title="AR hearing")
    await _seed_pending_hearing(factory, jurisdiction="MS", title="MS hearing")

    resp = await c.get(f"{BASE}/hearings/pending")
    assert resp.status_code == 200, resp.text
    hearings = resp.json()["hearings"]
    assert {h["jurisdiction"] for h in hearings} == {"AR", "MS"}


async def test_pending_list_scoped_to_ms(client):
    c, factory = client
    await _seed_pending_hearing(factory, jurisdiction="AR", title="AR hearing")
    ms_id = await _seed_pending_hearing(factory, jurisdiction="MS", title="MS hearing")

    resp = await c.get(f"{BASE}/hearings/pending", params={"jurisdiction": "MS"})
    assert resp.status_code == 200, resp.text
    hearings = resp.json()["hearings"]
    assert len(hearings) == 1
    assert hearings[0]["hearing_id"] == str(ms_id)
    assert hearings[0]["jurisdiction"] == "MS"


async def test_pending_list_jurisdiction_is_case_insensitive(client):
    c, factory = client
    ar_id = await _seed_pending_hearing(factory, jurisdiction="AR", title="AR hearing")
    await _seed_pending_hearing(factory, jurisdiction="MS", title="MS hearing")

    resp = await c.get(f"{BASE}/hearings/pending", params={"jurisdiction": "ar"})
    assert resp.status_code == 200, resp.text
    hearings = resp.json()["hearings"]
    assert [h["hearing_id"] for h in hearings] == [str(ar_id)]
    assert hearings[0]["jurisdiction"] == "AR"


# --- candidate-search scoping -------------------------------------------------

AR_LEG = uuid.uuid4()
MS_LEG = uuid.uuid4()

_ROSTER = {
    "AR": [
        {
            "id": str(AR_LEG),
            "full_name": "Jonathan Dismang",
            "chamber": "senate",
            "party": "R",
            "arkleg_member_id": "401",
            "jurisdiction": "AR",
        }
    ],
    "MS": [
        {
            "id": str(MS_LEG),
            "full_name": "John Horhn",
            "chamber": "senate",
            "party": "D",
            "arkleg_member_id": "9001",
            "jurisdiction": "MS",
        }
    ],
}


@pytest.fixture
def fake_roster(monkeypatch):
    """Replace the platform-api network fetch with per-state fixtures and reset
    the in-process legislator cache so each test starts clean."""
    import legtrack_media.platform as platform

    platform._legislators_cache.clear()

    async def fake_fetch(jurisdiction=None):
        if jurisdiction in _ROSTER:
            return list(_ROSTER[jurisdiction])
        return [row for rows in _ROSTER.values() for row in rows]

    monkeypatch.setattr(platform, "_fetch_all_legislators", fake_fetch)
    yield
    platform._legislators_cache.clear()


async def test_search_ms_excludes_ar_legislator(client, fake_roster):
    c, _ = client
    # "Dismang" is AR — an MS-scoped search must not surface him.
    resp = await c.get(f"{BASE}/search", params={"q": "dismang", "jurisdiction": "MS"})
    assert resp.status_code == 200, resp.text
    legs = [r for r in resp.json()["results"] if r["kind"] == "legislator"]
    assert legs == []


async def test_search_ms_returns_ms_legislator(client, fake_roster):
    c, _ = client
    resp = await c.get(f"{BASE}/search", params={"q": "horhn", "jurisdiction": "MS"})
    assert resp.status_code == 200, resp.text
    legs = [r for r in resp.json()["results"] if r["kind"] == "legislator"]
    assert [r["name"] for r in legs] == ["John Horhn"]
    assert legs[0]["legislator_id"] == str(MS_LEG)


async def test_search_ar_returns_ar_legislator(client, fake_roster):
    c, _ = client
    resp = await c.get(f"{BASE}/search", params={"q": "dismang", "jurisdiction": "AR"})
    assert resp.status_code == 200, resp.text
    legs = [r for r in resp.json()["results"] if r["kind"] == "legislator"]
    assert [r["name"] for r in legs] == ["Jonathan Dismang"]
