"""Provisional live-capture records end to end against a real Postgres.

  * An ended hearing the live service heard becomes a readable 'provisional' hearing with
    unnamed segments and no video, about a minute after SLIQ reports it ended.
  * The archive's /internal/hearings/ready adopts that same row: same id, no second row,
    status 'downloaded' with the live flag pending, segments kept until the handoff.
  * Neither the AssemblyAI queue nor the handoff queue takes a provisional row, so nothing is
    transcribed twice; after adoption only the handoff queue takes it.
  * The handoff's write replaces the provisional segments and drops the marker.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_live_provisional_db.py
"""
from __future__ import annotations

import os
from datetime import date

import pytest
from sqlalchemy import select

import legtrack_media.api.internal as internal_mod
import legtrack_media.live_feed as live_feed
import legtrack_media.live_provisional as provisional_mod
import legtrack_media.local_transcription as local_mod
from legtrack_media.config import get_settings

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set, DB integration test skipped"
)

PUBLIC = "/api/modules/media"
READY = "/internal/hearings/ready"
CID = "34546"
D = date(2026, 11, 17)
SLIQ_URL = f"https://sg001-harmony.sliq.net/00284/Harmony/en/PowerBrowser/PowerBrowserV2/20261117/-1/{CID}"


class Feed:
    """Stands in for the live service's public feed."""

    def __init__(self):
        self.status = "ended"
        self.turns = [self.turn(i) for i in range(4)]
        self.last_received_at = "2026-11-17T16:00:00Z"

    @staticmethod
    def turn(i):
        return {"connection_id": "c1", "turn_id": i, "start_ms": i * 5_000, "end_ms": i * 5_000 + 4_000,
                "text": f"Live turn {i}.", "received_at": "2026-11-17T16:00:00Z", "revision": 1,
                "words": [{"text": "Live", "start_ms": i * 5_000, "end_ms": i * 5_000 + 400, "confidence": 0.9}]}

    async def hearings(self):
        return [{"id": CID, "title": "House Organizational Meeting", "mode": "live",
                 "status": self.status, "source_url": SLIQ_URL}]

    async def coverage(self, content_id):
        return {"final_segments": len(self.turns), "connections": 1, "last_received_at": self.last_received_at}

    async def transcript(self, content_id):
        return {"segments": self.turns}


@pytest.fixture
async def factory():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.db as db_mod
    import legtrack_media.models  # noqa: F401, registers tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    fac = async_sessionmaker(eng, expire_on_commit=False)
    # session_scope() (the publisher, persist) uses the module sessionmaker.
    prev_engine, prev_maker = db_mod._engine, db_mod._sessionmaker
    db_mod._engine, db_mod._sessionmaker = eng, fac
    try:
        yield fac
    finally:
        db_mod._engine, db_mod._sessionmaker = prev_engine, prev_maker
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()


@pytest.fixture
def feed(monkeypatch):
    f = Feed()
    monkeypatch.setattr(live_feed, "hearings", f.hearings)
    monkeypatch.setattr(live_feed, "coverage", f.coverage)
    monkeypatch.setattr(live_feed, "transcript", f.transcript)
    s = get_settings()
    monkeypatch.setattr(s, "live_min_final_segments", 3)
    monkeypatch.setattr(s, "live_handoff_wait_minutes", 360)
    monkeypatch.setattr(s, "live_provisional_lookback_days", 2)

    async def _no_link(*args, **kwargs):
        return None, None

    async def _no_slug(*args, **kwargs):
        return None

    monkeypatch.setattr(provisional_mod, "resolve_platform_link", _no_link)
    monkeypatch.setattr(internal_mod, "resolve_platform_link", _no_link)
    monkeypatch.setattr(internal_mod, "resolve_scheduled_meeting_by_slug", _no_slug)
    return f


@pytest.fixture
async def client(factory, feed):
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


def _ready(**over):
    body = {
        "arkleg_hearing_id": "2026-11-17-house-organizational-meeting",
        "title": "HOUSE ORGANIZATIONAL MEETING",
        "date": D.isoformat(),
        "video_url": "https://cdn.example.test/v.mp4",
        "audio_url": "https://cdn.example.test/a.m4a",
        "sliq_content_id": CID,
    }
    body.update(over)
    return body


async def _rows(factory):
    from legtrack_media.models import Hearing

    async with factory() as s:
        return list((await s.execute(
            select(Hearing).where(Hearing.sliq_content_id == CID).order_by(Hearing.created_at)
        )).scalars().all())


async def _segments(factory, hearing_id):
    from legtrack_media.models import TranscriptSegment

    async with factory() as s:
        return list((await s.execute(
            select(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing_id)
            .order_by(TranscriptSegment.idx)
        )).scalars().all())


async def test_ended_hearing_gets_a_provisional_transcript(client, factory, feed):
    counts = await provisional_mod.publish_pass(today=D)
    assert counts["published"] == 1

    [row] = await _rows(factory)
    assert row.ingest_status == "provisional"
    assert row.arkleg_hearing_id == f"live-sliq-{CID}"
    assert (row.title, row.date, row.jurisdiction) == ("House Organizational Meeting", D, "AR")
    assert row.video_url is None and row.audio_url is None
    assert row.post_processing_flags["live_provisional"]["clock"] == "live_capture"
    segs = await _segments(factory, row.id)
    assert [s.text for s in segs] == [f"Live turn {i}." for i in range(4)]

    r = await client.get(f"{PUBLIC}/hearings/{row.id}/transcript")
    assert r.status_code == 200
    body = r.json()
    assert body["transcript_provisional"] is True
    assert body["video_url"] is None and body["audio_url"] is None
    assert body["segment_count"] == 4

    listed = {h["hearing_id"]: h for h in (await client.get(f"{PUBLIC}/hearings")).json()["hearings"]}
    assert listed[str(row.id)]["transcript_provisional"] is True
    assert listed[str(row.id)]["has_transcript"] is True


async def test_unnamed_speaker_stays_unnamed(client, factory, feed):
    await provisional_mod.publish_pass(today=D)
    [row] = await _rows(factory)
    assert all(s.diarization_label is None and s.legislator_id is None for s in await _segments(factory, row.id))

    body = (await client.get(f"{PUBLIC}/hearings/{row.id}/transcript", params={"shape": "turns"})).json()
    assert {s["speaker"] for s in body["segments"]} == {None}
    assert {t["speaker"] for t in body["turns"]} == {None}


async def test_still_running_or_too_short_is_not_published(client, factory, feed):
    feed.status = "running"
    assert (await provisional_mod.publish_pass(today=D))["published"] == 0
    feed.status, feed.turns = "ended", feed.turns[:2]
    assert (await provisional_mod.publish_pass(today=D))["too_short"] == 1
    assert await _rows(factory) == []


async def test_later_finals_refresh_the_provisional_row(client, factory, feed):
    await provisional_mod.publish_pass(today=D)
    assert (await provisional_mod.publish_pass(today=D))["unchanged"] == 1

    feed.turns.append(feed.turn(4))
    feed.last_received_at = "2026-11-17T16:01:00Z"
    assert (await provisional_mod.publish_pass(today=D))["refreshed"] == 1
    [row] = await _rows(factory)
    assert len(await _segments(factory, row.id)) == 5


async def test_ready_upgrades_the_same_row(client, factory, feed):
    await provisional_mod.publish_pass(today=D)
    [before] = await _rows(factory)

    r = await client.post(READY, json=_ready())
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["id"] == str(before.id)
    assert out["created"] is False
    assert out["ingest_status"] == "downloaded"

    [after] = await _rows(factory)  # one row for the recording, none superseded
    assert after.id == before.id
    assert after.superseded_by_hearing_id is None
    assert after.arkleg_hearing_id == "2026-11-17-house-organizational-meeting"
    assert after.title == "HOUSE ORGANIZATIONAL MEETING"
    assert after.video_url == "https://cdn.example.test/v.mp4"
    assert after.ingest_status == "downloaded"
    assert after.ingest_status_at > before.ingest_status_at
    assert after.post_processing_flags["live"]["status"] == "pending"
    assert "live_provisional" in after.post_processing_flags
    # Readers keep the provisional text until the handoff replaces it, still without video.
    assert len(await _segments(factory, after.id)) == 4
    body = (await client.get(f"{PUBLIC}/hearings/{after.id}/transcript")).json()
    assert body["transcript_provisional"] is True and body["video_url"] is None

    # A repeat ready call is the ordinary idempotent path on the adopted row.
    again = (await client.post(READY, json=_ready())).json()
    assert again["id"] == str(before.id) and again["created"] is False
    assert len(await _rows(factory)) == 1

    # The publisher leaves an adopted recording alone.
    assert (await provisional_mod.publish_pass(today=D))["held"] == 1
    assert len(await _segments(factory, after.id)) == 4


async def test_publisher_never_adds_a_row_beside_an_archive_record(client, factory, feed):
    assert (await client.post(READY, json=_ready())).json()["created"] is True
    assert (await provisional_mod.publish_pass(today=D))["held"] == 1
    [row] = await _rows(factory)
    assert row.ingest_status == "downloaded"
    assert "live_provisional" not in row.post_processing_flags


async def test_worker_does_not_double_transcribe(client, factory, feed):
    from legtrack_media.live_handoff import live_queue
    from legtrack_media.worker import load_unsubmitted_hearings

    async def queues():
        async with factory() as s:
            batch = [h.id for h in await load_unsubmitted_hearings(s, 50)]
            live = [h.id for h in (await s.execute(live_queue())).scalars().all()]
        return batch, live

    await provisional_mod.publish_pass(today=D)
    [row] = await _rows(factory)
    assert await queues() == ([], [])  # provisional: no queue takes it

    await client.post(READY, json=_ready())
    assert await queues() == ([], [row.id])  # adopted: the handoff takes it, AssemblyAI waits


async def test_handoff_replaces_the_provisional_segments(client, factory, feed, monkeypatch):
    async def _passes(hearing, db):
        return dict(hearing.post_processing_flags or {})

    monkeypatch.setattr(local_mod, "run_post_transcription_passes", _passes)
    await provisional_mod.publish_pass(today=D)
    await client.post(READY, json=_ready())
    [row] = await _rows(factory)

    result = {
        "utterances": [
            {"text": "Archive turn one.", "start": 61_000, "end": 64_000, "speaker": "A", "confidence": 0.95},
            {"text": "Archive turn two.", "start": 65_000, "end": 69_000, "speaker": "B", "confidence": 0.95},
        ],
        "meta": {"asr": "live", "turns": 2, "host": "test", "speakers": 2},
    }
    assert await local_mod.persist(row.id, result, provider="live",
                                   flags_extra={"live": {"status": "used"}}) == "transcribed"

    [after] = await _rows(factory)
    assert after.id == row.id
    assert after.ingest_status == "transcribing"
    assert "live_provisional" not in after.post_processing_flags
    assert after.post_processing_flags["live"] == {"status": "used"}
    assert [s.text for s in await _segments(factory, row.id)] == ["Archive turn one.", "Archive turn two."]

    body = (await client.get(f"{PUBLIC}/hearings/{row.id}/transcript")).json()
    assert body["transcript_provisional"] is False
    assert body["video_url"] == "https://cdn.example.test/v.mp4"
    # Diarization labels alone never name anyone.
    assert {s["speaker"] for s in body["segments"]} == {None}
    assert await provisional_mod.publish_pass(today=D) == {
        "ended": 1, "published": 0, "refreshed": 0, "held": 1, "too_short": 0, "unchanged": 0}


async def test_list_says_video_pending_until_the_recording_stands(client, factory, feed):
    """The platform's video SLA watch reads has_video and ingest_status_at."""
    await provisional_mod.publish_pass(today=D)
    [row] = await _rows(factory)
    listed = {h["hearing_id"]: h for h in (await client.get(f"{PUBLIC}/hearings")).json()["hearings"]}
    h = listed[str(row.id)]
    assert h["has_transcript"] is True and h["has_video"] is False
    assert h["ingest_status_at"] is not None
    # Adopted by the archive but still on the provisional text: no video yet.
    assert (await client.post(READY, json=_ready())).status_code == 200
    listed = {h["hearing_id"]: h for h in (await client.get(f"{PUBLIC}/hearings")).json()["hearings"]}
    assert listed[str(row.id)]["has_video"] is False
