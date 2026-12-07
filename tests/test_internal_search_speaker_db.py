"""POST /internal/search with `speaker`: only lines the public transcript
would name as that legislator (speakers/published.py's bar).

  * speaker_v2 (auto tier) and manual lines count; a manual line on a label the
    cluster_bulk pass confirmed does not, nor does v1 voice_match, nor anyone
    else's line.
  * The filter applies to both the keyword and the vector list; moments are
    not returned for a speaker search.
  * A legislator the platform roster has no name for matches nothing, since
    the public transcript leaves their lines unnamed.

SKIPPED unless MEDIA_TEST_DATABASE_URL points at a Postgres with pgvector.
"""

from __future__ import annotations

import os
import random
import types
import uuid
from datetime import date

import pytest
from sqlalchemy import text

from legtrack_media.api import internal_search
from legtrack_media.semsearch.spec import EMBED_DIMS

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)
MODEL = "test-model"

# Mirrors alembic 0018_segment_embeddings (minus the HNSW index).
_DDL = """
CREATE TABLE IF NOT EXISTS segment_embeddings (
    id BIGSERIAL PRIMARY KEY,
    hearing_id UUID NOT NULL REFERENCES hearings(id) ON DELETE CASCADE,
    segment_idx INTEGER NOT NULL,
    content_sha256 VARCHAR(64) NOT NULL,
    model VARCHAR(64) NOT NULL,
    embedding vector(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_segment_embeddings_key UNIQUE (hearing_id, segment_idx, model)
)
"""


def _vec(seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(EMBED_DIMS)]


def _lit(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


@pytest.fixture
async def client(monkeypatch):
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.auth import require_internal_token
    from legtrack_media.db import Base, get_session
    from legtrack_media.main import app

    monkeypatch.setattr(
        internal_search, "get_settings", lambda: types.SimpleNamespace(embed_model=MODEL)
    )
    eng = create_async_engine(DB_URL, future=True)
    try:
        async with eng.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    except Exception:
        await eng.dispose()
        pytest.skip("pgvector not available on MEDIA_TEST_DATABASE_URL")
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(_DDL))
    factory = async_sessionmaker(eng, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_internal_token] = lambda: None
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()
    async with eng.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS segment_embeddings"))
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


def _roster(monkeypatch, named: dict[uuid.UUID, str]) -> None:
    async def by_id():
        return {str(k): {"id": str(k), "full_name": v} for k, v in named.items()}

    monkeypatch.setattr(internal_search.platform, "get_legislators_by_id", by_id)


async def _seed(factory, word: str, me: uuid.UUID, other: uuid.UUID) -> uuid.UUID:
    from legtrack_media.models import Hearing, SpeakerConfirmation, TranscriptSegment

    # (label, legislator, source_method) per segment idx.
    lines = [
        ("A", me, "speaker_v2"),   # 0 auto tier: counts
        ("B", me, "manual"),       # 1 verified: counts
        ("C", me, "manual"),       # 2 bulk-confirmed label: hidden
        ("D", me, "voice_match"),  # 3 v1: hidden
        ("E", other, "speaker_v2"),  # 4 someone else
    ]
    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="matched",
            jurisdiction="AR", title="Revenue and Tax", date=date(2026, 9, 1),
            video_url="https://cdn.example/h.mp4", duration_ms=3_600_000,
        )
        s.add(h)
        await s.flush()
        for i, (label, leg, method) in enumerate(lines):
            s.add(TranscriptSegment(
                hearing_id=h.id, idx=i, diarization_label=label, legislator_id=leg,
                start_ms=i * 10_000, end_ms=i * 10_000 + 8_000,
                text=f"line {i} about {word} assessments", source_method=method,
            ))
        s.add(SpeakerConfirmation(
            hearing_id=h.id, diarization_label="C", action="approve",
            legislator_id=me, acted_by="bulk", detail={"source": "cluster_bulk"},
        ))
        await s.commit()
        for i in range(len(lines)):
            await s.execute(
                text(
                    "INSERT INTO segment_embeddings (hearing_id, segment_idx, content_sha256, model, embedding) "
                    "VALUES (:h, :i, 'x', :m, CAST(:e AS vector))"
                ),
                {"h": h.id, "i": i, "m": MODEL, "e": _lit(_vec(i))},
            )
        await s.commit()
        return h.id


@needs_db
async def test_speaker_filter_keeps_only_publicly_named_lines(client, monkeypatch):
    c, factory = client
    word = "zq" + uuid.uuid4().hex[:8]
    me, other = uuid.uuid4(), uuid.uuid4()
    _roster(monkeypatch, {me: "Rep. Me", other: "Rep. Other"})
    hid = await _seed(factory, word, me, other)

    # Keyword list.
    r = await c.post("/internal/search", json={"q": word, "speaker": str(me), "limit": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert sorted(h["segment_idx"] for h in body["transcripts"]["keyword"]) == [0, 1]
    assert body["moments"] is None
    assert all("speaker" not in h for h in body["transcripts"]["keyword"])

    # Vector list: the query vector IS a hidden line's vector, and that line
    # still never comes back.
    for hidden in (2, 3, 4):
        r = await c.post(
            "/internal/search",
            json={
                "q": word, "keyword": False, "speaker": str(me), "limit": 10,
                "embedding": _vec(hidden), "model": MODEL, "types": ["transcripts"],
            },
        )
        assert r.status_code == 200, r.text
        sem = r.json()["transcripts"]["semantic"]
        assert {(h["hearing_id"], h["segment_idx"]) for h in sem} == {(str(hid), 0), (str(hid), 1)}

    # The best match comes first.
    r = await c.post(
        "/internal/search",
        json={
            "q": word, "keyword": False, "speaker": str(me),
            "embedding": _vec(1), "model": MODEL, "types": ["transcripts"],
        },
    )
    sem = r.json()["transcripts"]["semantic"]
    assert sem[0]["segment_idx"] == 1 and sem[0]["score"] > 0.99

    # Without the filter everyone's lines are back.
    r = await c.post("/internal/search", json={"q": word, "limit": 10, "types": ["transcripts"]})
    assert len(r.json()["transcripts"]["keyword"]) == 5


@needs_db
async def test_speaker_without_public_name_matches_nothing(client, monkeypatch):
    c, factory = client
    word = "zq" + uuid.uuid4().hex[:8]
    me, other = uuid.uuid4(), uuid.uuid4()
    await _seed(factory, word, me, other)
    req = {
        "q": word, "speaker": str(me), "limit": 10, "types": ["transcripts"],
        "embedding": _vec(0), "model": MODEL,
    }
    for roster in ({}, {me: "  "}):
        _roster(monkeypatch, roster)
        r = await c.post("/internal/search", json=req)
        assert r.status_code == 200, r.text
        assert r.json()["transcripts"] == {"keyword": [], "semantic": []}

    async def down():
        raise RuntimeError("platform unreachable")

    monkeypatch.setattr(internal_search.platform, "get_legislators_by_id", down)
    r = await c.post("/internal/search", json=req)
    assert r.json()["transcripts"] == {"keyword": [], "semantic": []}
