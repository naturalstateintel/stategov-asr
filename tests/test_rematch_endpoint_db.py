"""DB-integration tests for POST /admin/items/{id}/rematch.

Needs a real Postgres (the module owns its own DB, and the queue/profile rows use
JSONB). SKIPPED unless ``MEDIA_TEST_DATABASE_URL`` is set, so the pure-function
suite stays runnable without a database. To run locally:

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_rematch_endpoint_db.py

Schema is built from ORM metadata (not alembic) for isolation. The endpoint is
exercised through the FastAPI app with ``get_session`` + ``require_admin``
overridden.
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
async def client(engine, monkeypatch):
    """A TestClient with get_session bound to the test engine, require_admin
    stubbed, and the platform legislator lookup faked."""
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker

    import legtrack_media.api.admin as admin_mod
    from legtrack_media.auth import require_admin
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_admin] = lambda: "test@admin"

    # Profiles A and B — fake the platform display lookup so hydration works
    # without a network call to the platform API.
    async def fake_legislators_by_id():
        return {
            str(LEG_A): {"full_name": "Jonathan Dismang", "chamber": "Senate", "party": "R"},
            str(LEG_B): {"full_name": "Bart Hester", "chamber": "Senate", "party": "R"},
        }

    monkeypatch.setattr(admin_mod, "get_legislators_by_id", fake_legislators_by_id)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


# Stable ids so the fake legislator lookup matches the seeded profiles.
LEG_A = uuid.uuid4()
LEG_B = uuid.uuid4()
PROFILE_A = uuid.uuid4()
PROFILE_B = uuid.uuid4()

BASE = "/api/modules/media/admin"


def _vec(*nonzero):
    """A clean EMBEDDING_DIM-length vector with the given leading components
    (rest zero) — coerce_vectors drops anything not exactly EMBEDDING_DIM."""
    from legtrack_media.speakers.embeddings import EMBEDDING_DIM

    v = [0.0] * EMBEDDING_DIM
    for i, x in enumerate(nonzero):
        v[i] = float(x)
    return v


async def _seed(factory, *, embeddings, candidates, status="pending", with_profiles=True):
    from legtrack_media.models import Hearing, SpeakerReviewQueue, VoiceProfile

    async with factory() as s:
        h = Hearing(arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="matched")
        s.add(h)
        await s.flush()
        if with_profiles:
            # A points along x, B along y — a query near x must rank A first.
            s.add(VoiceProfile(id=PROFILE_A, speaker_kind="legislator",
                               legislator_id=LEG_A, centroid=_vec(1.0, 0.0), sample_count=5,
                               identity_verified_at=datetime.now(timezone.utc)))
            s.add(VoiceProfile(id=PROFILE_B, speaker_kind="legislator",
                               legislator_id=LEG_B, centroid=_vec(0.0, 1.0), sample_count=5,
                               identity_verified_at=datetime.now(timezone.utc)))
        item = SpeakerReviewQueue(
            hearing_id=h.id, diarization_label="SPK_04",
            embeddings=embeddings, candidates=candidates, status=status,
        )
        s.add(item)
        await s.flush()
        await s.commit()
        return item.id


async def _fetch_item(factory, item_id):
    from sqlalchemy import select

    from legtrack_media.models import SpeakerReviewQueue

    async with factory() as s:
        return (
            await s.execute(select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id))
        ).scalar_one()


async def test_rematch_refreshes_candidates_to_nearest_profile(client):
    c, factory = client
    # Embeddings near profile A; stale candidates wrongly point at B first.
    item_id = await _seed(
        factory,
        embeddings=[_vec(1.0, 0.0), _vec(0.95, 0.05)],
        candidates=[{"voice_profile_id": str(PROFILE_B), "similarity": 0.20}],
    )
    resp = await c.post(f"{BASE}/items/{item_id}/rematch")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refreshed"] is True
    assert body["candidates"][0]["voice_profile_id"] == str(PROFILE_A)
    assert body["candidates"][0]["name"] == "Jonathan Dismang"
    assert body["top_similarity"] > 0.9

    # Persisted to the row, and status untouched (observe-only).
    row = await _fetch_item(factory, item_id)
    assert row.status == "pending"
    assert row.candidates[0]["voice_profile_id"] == str(PROFILE_A)


async def test_rematch_noop_without_embeddings(client):
    c, factory = client
    item_id = await _seed(
        factory, embeddings=None,
        candidates=[{"voice_profile_id": str(PROFILE_B), "similarity": 0.20}],
    )
    resp = await c.post(f"{BASE}/items/{item_id}/rematch")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refreshed"] is False
    # Candidates returned unchanged (still B), row not mutated.
    row = await _fetch_item(factory, item_id)
    assert row.candidates[0]["voice_profile_id"] == str(PROFILE_B)


async def test_rematch_noop_without_profiles(client):
    c, factory = client
    item_id = await _seed(
        factory, embeddings=[_vec(1.0, 0.0)],
        candidates=[], with_profiles=False,
    )
    resp = await c.post(f"{BASE}/items/{item_id}/rematch")
    assert resp.status_code == 200, resp.text
    assert resp.json()["refreshed"] is False


async def test_rematch_rejects_resolved_item(client):
    c, factory = client
    item_id = await _seed(
        factory, embeddings=[_vec(1.0, 0.0)],
        candidates=[], status="resolved",
    )
    resp = await c.post(f"{BASE}/items/{item_id}/rematch")
    assert resp.status_code == 409


async def test_rematch_404_unknown_item(client):
    c, _factory = client
    resp = await c.post(f"{BASE}/items/999999/rematch")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Negative filter — the "No" button (POST /items/{id}/reject)
# ---------------------------------------------------------------------------


async def test_reject_filters_candidate_and_persists(client):
    c, factory = client
    # Two candidates; reject the top (A) -> only B remains, A persisted as rejected.
    item_id = await _seed(
        factory,
        embeddings=[_vec(1.0, 0.0)],
        candidates=[
            {"voice_profile_id": str(PROFILE_A), "similarity": 0.6},
            {"voice_profile_id": str(PROFILE_B), "similarity": 0.4},
        ],
    )
    resp = await c.post(
        f"{BASE}/items/{item_id}/reject",
        json={"voice_profile_id": str(PROFILE_A)},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["rejected_count"] == 1
    vpids = [cand["voice_profile_id"] for cand in body["candidates"]]
    assert str(PROFILE_A) not in vpids
    assert str(PROFILE_B) in vpids

    row = await _fetch_item(factory, item_id)
    assert str(PROFILE_A) in (row.rejected_profile_ids or [])
    assert row.status == "pending"  # reject never resolves


async def test_reject_excluded_from_rematch(client):
    c, factory = client
    # Embeddings near A; reject A; rematch must NOT bring A back as a candidate.
    item_id = await _seed(
        factory,
        embeddings=[_vec(1.0, 0.0)],
        candidates=[{"voice_profile_id": str(PROFILE_A), "similarity": 0.2}],
    )
    await c.post(
        f"{BASE}/items/{item_id}/reject",
        json={"voice_profile_id": str(PROFILE_A)},
    )
    resp = await c.post(f"{BASE}/items/{item_id}/rematch")
    assert resp.status_code == 200, resp.text
    vpids = [cand["voice_profile_id"] for cand in resp.json()["candidates"]]
    assert str(PROFILE_A) not in vpids  # rejected stays filtered after rematch


async def test_reject_rejects_resolved_item(client):
    c, factory = client
    item_id = await _seed(
        factory, embeddings=[_vec(1.0, 0.0)], candidates=[], status="resolved"
    )
    resp = await c.post(
        f"{BASE}/items/{item_id}/reject",
        json={"voice_profile_id": str(PROFILE_A)},
    )
    assert resp.status_code == 409
