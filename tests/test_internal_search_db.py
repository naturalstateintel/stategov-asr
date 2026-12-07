"""POST /internal/search — the media half of platform global search
(specs/global-search.md).

  * Token-gated like every /internal route (no DB needed for that check).
  * Keyword lists: every query term present, exact phrase first; moments
    match on title or quote; superseded hearings never surface.
  * A vector from a different model is never compared: semantic is skipped
    and reported, keyword still answers.

DB tests SKIPPED unless MEDIA_TEST_DATABASE_URL is set (plain Postgres is
enough; nothing here touches pgvector).
"""

from __future__ import annotations

import os
import uuid
from datetime import date

import pytest
from fastapi.testclient import TestClient

from legtrack_media.api.internal_search import like_pattern, query_terms
from legtrack_media.main import app
from legtrack_media.semsearch.spec import EMBED_DIMS

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)


def test_internal_search_rejects_without_token() -> None:
    resp = TestClient(app).post("/internal/search", json={"q": "vouchers"})
    assert resp.status_code in (401, 503)


def test_query_terms_and_like_pattern() -> None:
    assert query_terms("School vouchers, school a") == ["school", "vouchers"]
    assert like_pattern("100%_a\\b") == "%100\\%\\_a\\\\b%"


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

    from legtrack_media.auth import require_admin, require_internal_token
    from legtrack_media.db import get_session

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_internal_token] = lambda: None
    app.dependency_overrides[require_admin] = lambda: "test@admin"

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


async def _seed(factory, texts: list[str], *, title="Senate Education", superseded=False):
    from legtrack_media.models import Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            ingest_status="matched",
            jurisdiction="AR",
            title=title,
            date=date(2025, 2, 4),
            video_url="https://cdn.example/h.mp4",
            duration_ms=3_600_000,
        )
        s.add(h)
        await s.flush()
        if superseded:
            h.superseded_by_hearing_id = h.id
        for i, t in enumerate(texts):
            s.add(
                TranscriptSegment(
                    hearing_id=h.id, idx=i, diarization_label="A",
                    start_ms=i * 10_000, end_ms=i * 10_000 + 8_000, text=t,
                    source_method="unknown",
                )
            )
        await s.commit()
        return h.id


@needs_db
async def test_keyword_transcripts_and_moments(client):
    c, factory = client
    word = "zq" + uuid.uuid4().hex[:8]
    hid = await _seed(
        factory,
        [
            f"the {word} plan and the vouchers",      # both terms, not the phrase
            f"we discussed {word} vouchers today",    # exact phrase
            "nothing relevant here",
        ],
    )
    hidden = await _seed(factory, [f"{word} vouchers in a superseded copy"], superseded=True)

    w = await c.post(
        f"/api/modules/media/admin/hearings/{hid}/moments",
        json={"moments": [{
            "start_ms": 10_000, "end_ms": 18_000, "seg_start_idx": 1, "seg_end_idx": 1,
            "title": f"Debate on {word} vouchers", "kind": "bill_discussion",
            "quote": "we discussed it", "score": 0.8, "source_method": "unknown",
        }]},
    )
    assert w.status_code == 200, w.text

    r = await c.post("/internal/search", json={"q": f"{word} vouchers", "limit": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["semantic_skipped"] is None

    kw = body["transcripts"]["keyword"]
    assert [(h["hearing_id"], h["segment_idx"]) for h in kw] == [
        (str(hid), 1), (str(hid), 0),
    ]
    assert all(h["hearing_id"] != str(hidden) for h in kw)
    assert body["transcripts"]["semantic"] == []

    moments = body["moments"]["keyword"]
    assert len(moments) == 1
    m = moments[0]
    assert m["hearing_id"] == str(hid)
    assert m["seg_start_idx"] == 1 and isinstance(m["moment_id"], int)
    assert "speaker" not in m


@needs_db
async def test_model_mismatch_skips_semantic(client):
    c, factory = client
    word = "zq" + uuid.uuid4().hex[:8]
    await _seed(factory, [f"talk about {word}"])
    r = await c.post(
        "/internal/search",
        json={
            "q": word,
            "embedding": [0.1] * EMBED_DIMS,
            "model": "some-other-model",
            "types": ["transcripts"],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "some-other-model" in body["semantic_skipped"]
    assert body["moments"] is None
    assert len(body["transcripts"]["keyword"]) == 1
    assert body["transcripts"]["semantic"] == []


@needs_db
async def test_keyword_false_returns_semantic_lists_only(client):
    c, factory = client
    word = "zq" + uuid.uuid4().hex[:8]
    await _seed(factory, [f"talk about {word}"])
    r = await c.post(
        "/internal/search",
        json={"q": word, "keyword": False, "types": ["transcripts", "moments"]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["transcripts"] == {"keyword": [], "semantic": []}
    assert body["moments"] == {"keyword": [], "semantic": []}
    # Same query with keyword on (the default) finds the segment.
    r = await c.post("/internal/search", json={"q": word, "types": ["transcripts"]})
    assert len(r.json()["transcripts"]["keyword"]) == 1
