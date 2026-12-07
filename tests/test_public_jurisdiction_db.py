"""DB-integration tests for the AR/MS jurisdiction scope on the PUBLIC media
endpoints. SKIPPED unless ``MEDIA_TEST_DATABASE_URL`` is set. To run:

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_public_jurisdiction_db.py

The load-bearing property is the SEARCH default: bill numbers repeat across
states ("HB 1001" exists in both AR and MS), so an un-scoped transcript search
would attribute Mississippi quotes to Arkansas bills — cross-state citation
pollution, the #1 trust failure mode. Omitted ⇒ AR; 'ALL' must be deliberate.
"""

from __future__ import annotations

import os
import uuid
from datetime import date

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

BASE = "/api/modules/media"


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

    from legtrack_media.db import get_session
    from legtrack_media.main import app

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


async def _seed_hearing_with_segment(factory, *, jurisdiction, title, text):
    from legtrack_media.models import Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            title=title,
            date=date(2026, 3, 30),
            ingest_status="matched",
            jurisdiction=jurisdiction,
        )
        s.add(h)
        await s.flush()
        s.add(
            TranscriptSegment(
                hearing_id=h.id,
                idx=0,
                start_ms=0,
                end_ms=1000,
                text=text,
                source_method="unknown",
            )
        )
        await s.commit()
        return h.id


@pytest.fixture
async def seeded(client):
    c, factory = client
    ar_id = await _seed_hearing_with_segment(
        factory, jurisdiction="AR", title="AR Revenue & Tax",
        text="Senator moves House Bill 1001 do pass",
    )
    ms_id = await _seed_hearing_with_segment(
        factory, jurisdiction="MS", title="MS Finance",
        text="The question is on House Bill 1001 as amended",
    )
    return c, ar_id, ms_id


# --- hearings list ------------------------------------------------------------


async def test_hearings_list_defaults_to_ar(seeded):
    c, ar_id, ms_id = seeded
    r = await c.get(f"{BASE}/hearings")
    assert r.status_code == 200, r.text
    body = r.json()
    ids = {h["hearing_id"] for h in body["hearings"]}
    assert str(ar_id) in ids and str(ms_id) not in ids
    assert body["total"] == 1
    assert all(h["jurisdiction"] == "AR" for h in body["hearings"])


async def test_hearings_list_scopes_to_ms_and_all_spans(seeded):
    c, ar_id, ms_id = seeded
    ms = (await c.get(f"{BASE}/hearings", params={"jurisdiction": "ms"})).json()
    assert {h["hearing_id"] for h in ms["hearings"]} == {str(ms_id)}
    assert ms["hearings"][0]["jurisdiction"] == "MS"

    both = (await c.get(f"{BASE}/hearings", params={"jurisdiction": "ALL"})).json()
    assert {h["hearing_id"] for h in both["hearings"]} == {str(ar_id), str(ms_id)}
    assert both["total"] == 2


# --- transcript search: the pollution guard ------------------------------------


async def test_search_default_excludes_other_state_for_same_bill_number(seeded):
    """'House Bill 1001' exists in BOTH seeded states. An un-scoped search must
    return only AR — an MS quote surfacing under an AR bill mention is the
    cross-state citation pollution this parameter exists to prevent."""
    c, ar_id, _ms_id = seeded
    r = await c.get(f"{BASE}/transcripts/search", params={"q": "House Bill 1001"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total"] == 1
    assert {h["hearing_id"] for h in body["hits"]} == {str(ar_id)}
    assert all(h["jurisdiction"] == "AR" for h in body["hits"])


async def test_search_scoped_and_all(seeded):
    c, ar_id, ms_id = seeded
    ms = (
        await c.get(
            f"{BASE}/transcripts/search",
            params={"q": "House Bill 1001", "jurisdiction": "MS"},
        )
    ).json()
    assert {h["hearing_id"] for h in ms["hits"]} == {str(ms_id)}
    assert ms["total"] == 1

    both = (
        await c.get(
            f"{BASE}/transcripts/search",
            params={"q": "House Bill 1001", "jurisdiction": "all"},
        )
    ).json()
    assert {h["hearing_id"] for h in both["hits"]} == {str(ar_id), str(ms_id)}
    assert both["total"] == 2
    assert {h["jurisdiction"] for h in both["hits"]} == {"AR", "MS"}


# --- transcript detail carries the badge field ---------------------------------


async def test_transcript_detail_carries_jurisdiction(seeded):
    c, _ar_id, ms_id = seeded
    r = await c.get(f"{BASE}/hearings/{ms_id}/transcript")
    assert r.status_code == 200, r.text
    assert r.json()["jurisdiction"] == "MS"
