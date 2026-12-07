"""DB-integration tests for local-body hearings sent in by The Docket.

The Docket (platform-api docket/video.py) registers a city, county or school
board meeting as a hearing with jurisdiction LOCAL and transcript_source
external, then imports its own transcript. These check that:

  * the row starts 'pending', so the worker never submits it to AssemblyAI;
  * audio_url stays required for the normal AssemblyAI path;
  * the transcript import moves it to 'transcribing';
  * public reads (default AR, and ALL) never list it;
  * the worker never voice-matches LOCAL speakers against legislator profiles.

Segment text and titles are from the Russellville City Council meeting of
September 17, 2026 (YouTube ocSG4U0Q2Bw).

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest
from sqlalchemy import select

from legtrack_media import worker
from legtrack_media.models import LOCAL_JURISDICTION, Hearing

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

READY = "/internal/hearings/ready"
KEY = "docket-yt-ocSG4U0Q2Bw"
PAYLOAD = {
    "arkleg_hearing_id": KEY,
    "title": "Russellville City Council: September 17, 2026 City Council Meeting",
    "date": "2026-09-17",
    "video_url": "https://www.youtube.com/watch?v=ocSG4U0Q2Bw",
    "jurisdiction": "LOCAL",
    "transcript_source": "external",
}
SEGMENTS = [
    {
        "idx": 0,
        "start_ms": 1_766_020,
        "end_ms": 1_773_860,
        "text": "I have a motion and a second to adopt.",
    },
    {
        "idx": 1,
        "start_ms": 1_773_860,
        "end_ms": 1_783_540,
        "text": "Ms. Gunn, can we have a roll call?",
    },
]


@pytest.fixture
async def factory():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401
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

    async def _session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[require_internal_token] = lambda: None
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


async def test_external_transcript_flow(client, factory):
    r = await client.post(READY, json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ingest_status"] == "pending"
    assert body["audio_url"] is None

    # The normal path still needs audio for AssemblyAI.
    bad = {**PAYLOAD, "arkleg_hearing_id": "docket-yt-other", "transcript_source": "assemblyai"}
    assert (await client.post(READY, json=bad)).status_code == 422

    # Idempotent: the same key answers with the same row.
    again = await client.post(READY, json=PAYLOAD)
    assert again.json()["id"] == body["id"] and again.json()["created"] is False

    r = await client.post(
        "/internal/transcripts/import",
        json={"arkleg_hearing_id": KEY, "duration_ms": 2_392_220, "segments": SEGMENTS},
    )
    assert r.status_code == 200 and r.json()["segments_written"] == 2

    async with factory() as s:
        h = (await s.execute(select(Hearing).where(Hearing.arkleg_hearing_id == KEY))).scalar_one()
    assert h.ingest_status == "transcribing"
    assert h.jurisdiction == LOCAL_JURISDICTION

    # Public reads default to AR, so a local meeting never shows up there.
    listed = (await client.get("/api/modules/media/hearings")).json()
    assert all(x["hearing_id"] != body["id"] for x in listed["hearings"])
    # 'ALL' spans the states, not local meetings; asking for LOCAL finds it.
    spanned = (await client.get("/api/modules/media/hearings?jurisdiction=ALL")).json()
    assert all(x["hearing_id"] != body["id"] for x in spanned["hearings"])
    local = (await client.get("/api/modules/media/hearings?jurisdiction=LOCAL")).json()
    assert [x["hearing_id"] for x in local["hearings"]] == [body["id"]]
    t = await client.get(f"/api/modules/media/hearings/{body['id']}/transcript")
    assert [s["text"] for s in t.json()["segments"]] == [s["text"] for s in SEGMENTS]


async def test_worker_never_voice_matches_local(factory, monkeypatch):
    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=KEY,
            ingest_status="transcribing",
            jurisdiction=LOCAL_JURISDICTION,
            title=PAYLOAD["title"],
            video_url=PAYLOAD["video_url"],
            audio_url="https://cdn.example/council.mp3",
        )
        s.add(h)
        await s.commit()

    @asynccontextmanager
    async def scope():
        async with factory() as db:
            yield db
            await db.commit()

    monkeypatch.setattr(worker, "session_scope", scope)
    monkeypatch.setattr(
        worker,
        "extract_speaker_embeddings_from_url",
        Mock(side_effect=AssertionError("local speakers must not be voice-matched")),
    )
    assert await worker.process_one_hearing(h) == "local_no_voice_match"
    async with factory() as s:
        assert (await s.get(Hearing, h.id)).ingest_status == "matched"
