"""Indexer pending/push for transcript segments, with the re-embed switch
(settings.embed_requeue_before) and the change-sweep interval.

  * New or changed segments are offered first; stale vectors for unchanged
    text only fill the room left in the batch, and only when the switch is on.
  * One push drains the stale set (created_at=now() on upsert).
  * Between change sweeps an edited segment waits; a new one never does.

SKIPPED unless MEDIA_TEST_DATABASE_URL points at a Postgres with pgvector
available (segment_embeddings is raw-SQL DDL, not on the ORM metadata).
"""

from __future__ import annotations

import hashlib
import os
import random
import types
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from legtrack_media.api import internal_embeddings
from legtrack_media.semsearch.spec import EMBED_DIMS

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)
TOKEN = "idx-test-token"
HEADERS = {"x-stateleg-indexer-token": TOKEN}
OLD = datetime(2026, 7, 1, tzinfo=timezone.utc)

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


@pytest.fixture
def settings(monkeypatch) -> types.SimpleNamespace:
    s = types.SimpleNamespace(
        embed_model="test-model", embed_indexer_token=TOKEN, embed_requeue_before=None
    )
    monkeypatch.setattr(internal_embeddings, "get_settings", lambda: s)
    monkeypatch.setattr(internal_embeddings, "CHANGE_SWEEP_S", 0.0)
    monkeypatch.setattr(internal_embeddings, "_last_sweep", None)
    return s


@pytest.fixture
async def factory():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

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
    yield async_sessionmaker(eng, expire_on_commit=False)
    async with eng.begin() as conn:
        await conn.execute(text("DROP TABLE IF EXISTS segment_embeddings"))
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


@pytest.fixture
async def client(factory, settings):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.db import get_session
    from legtrack_media.main import app

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c
    app.dependency_overrides.clear()


def _sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _vec(seed: int) -> str:
    rng = random.Random(seed)
    return "[" + ",".join(f"{rng.gauss(0, 1):.6f}" for _ in range(EMBED_DIMS)) + "]"


async def _seed(factory, texts: list[str]) -> uuid.UUID:
    from legtrack_media.models import Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            ingest_status="matched",
            jurisdiction="AR",
            title="Senate Education",
            date=date(2025, 2, 4),
            video_url="https://cdn.example/h.mp4",
            duration_ms=3_600_000,
        )
        s.add(h)
        await s.flush()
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


async def _embed(factory, hid, idx: int, sha: str, created_at) -> None:
    async with factory() as s:
        await s.execute(
            text(
                "INSERT INTO segment_embeddings "
                " (hearing_id, segment_idx, content_sha256, model, embedding, created_at) "
                "VALUES (:h, :i, :sha, 'test-model', CAST(:e AS vector), :at)"
            ),
            {"h": hid, "i": idx, "sha": sha, "e": _vec(idx), "at": created_at},
        )
        await s.commit()


def _keys(body) -> list[int]:
    return [it["segment_idx"] for it in body["items"]]


@needs_db
async def test_requeue_after_new_and_drains(client, factory, settings):
    texts = [
        f"Segment {i}: the committee discussed qyzlik reservoir inspections at length today, with members asking many questions."
        for i in range(4)
    ]
    hid = await _seed(factory, texts)
    await _embed(factory, hid, 1, _sha(texts[1]), OLD)                  # stale, unchanged
    fresh = datetime.now(timezone.utc) + timedelta(hours=1)
    await _embed(factory, hid, 2, _sha(texts[2]), fresh)                # current
    await _embed(factory, hid, 3, _sha("older wording"), OLD)           # text changed
    # segment 0 has no vector at all

    off = (await client.get("/internal/embeddings/pending", headers=HEADERS)).json()
    assert _keys(off) == [0, 3] and off["more"] is False

    settings.embed_requeue_before = datetime.now(timezone.utc)
    full = (await client.get("/internal/embeddings/pending", headers=HEADERS)).json()
    assert _keys(full) == [0, 3, 1]
    assert full["items"][2]["content_sha256"] == _sha(texts[1])

    # New/changed work fills the batch first; requeue waits for room.
    tight = (
        await client.get("/internal/embeddings/pending?limit=2", headers=HEADERS)
    ).json()
    assert _keys(tight) == [0, 3] and tight["more"] is True

    push = await client.post(
        "/internal/embeddings",
        headers=HEADERS,
        json={
            "model": "test-model",
            "items": [
                {
                    "hearing_id": it["hearing_id"],
                    "segment_idx": it["segment_idx"],
                    "content_sha256": it["content_sha256"],
                    "embedding": [0.01 * (k + 1)] * EMBED_DIMS,
                }
                for k, it in enumerate(full["items"])
            ],
        },
    )
    assert push.status_code == 200, push.text
    after = (await client.get("/internal/embeddings/pending", headers=HEADERS)).json()
    assert after["items"] == [] and after["more"] is False


@needs_db
async def test_edit_waits_for_change_sweep(client, factory, settings, monkeypatch):
    texts = [
        f"Segment {i}: the committee discussed qyzlik reservoir inspections at length today, with members asking many questions."
        for i in range(2)
    ]
    hid = await _seed(factory, texts)
    await _embed(factory, hid, 1, _sha("older wording"), OLD)  # text changed
    monkeypatch.setattr(internal_embeddings, "CHANGE_SWEEP_S", 900.0)
    internal_embeddings.sweep_done()

    between = (await client.get("/internal/embeddings/pending", headers=HEADERS)).json()
    assert _keys(between) == [0] and between["more"] is False

    monkeypatch.setattr(internal_embeddings, "_last_sweep", None)  # sweep due again
    due = (await client.get("/internal/embeddings/pending", headers=HEADERS)).json()
    assert _keys(due) == [0, 1]
    assert internal_embeddings._last_sweep is not None
