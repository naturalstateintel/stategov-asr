"""DB-integration test for the reassign-label override endpoint.

Reassigning an already voice-matched diarization label that has NO review-queue
row: the endpoint must CREATE a row, re-attribute the segments to the new
identity (source_method='manual'), and run the assign-segments override path —
all scoped by (hearing, diarization_label) instead of a queue item id.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres). The ECAPA
extractor is monkeypatched so no audio is fetched.

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_reassign_label_db.py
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


def _vec(seed: float):
    from legtrack_media.speakers.embeddings import EMBEDDING_DIM

    v = [0.0] * EMBEDDING_DIM
    v[0] = float(seed)
    return v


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
async def client(engine, monkeypatch):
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

    def fake_extract(clip_url, seg_dicts, *, min_embeddings=2, **_):
        label = seg_dicts[0]["speaker"] if seg_dicts else "X"
        embs = [_vec(i + 1) for i in range(len(seg_dicts))]
        return {label: embs} if len(embs) >= min_embeddings else {}

    monkeypatch.setattr(admin_mod, "extract_speaker_embeddings_from_url", fake_extract)

    # The reassign endpoint enrolls the voiceprint in a FastAPI BackgroundTask via
    # session_scope() (the request's session is closed by then). Point session_scope
    # at the test DB so that background write is exercised + assertable.
    import legtrack_media.db as dbm
    from legtrack_media.config import get_settings

    monkeypatch.setenv("DATABASE_URL", DB_URL)
    get_settings.cache_clear()
    dbm._engine = None
    dbm._sessionmaker = None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()
    dbm._engine = None
    dbm._sessionmaker = None
    get_settings.cache_clear()


async def _seed_voice_matched(factory):
    """A label 'E' with 3 voice_matched segments and NO review-queue row —
    exactly the state of a confidently auto-attributed speaker."""
    from legtrack_media.models import ExternalSpeaker, Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            ingest_status="matched",
            audio_url="https://example.test/clip.mp4",
        )
        s.add(h)
        await s.flush()
        for i in range(3):
            s.add(
                TranscriptSegment(
                    hearing_id=h.id, idx=i, diarization_label="E",
                    start_ms=i * 10_000, end_ms=i * 10_000 + 8_000,
                    text=f"seg {i}", source_method="voice_match",
                )
            )
        ext = ExternalSpeaker(
            display_name="Steve Unger", display_name_normalized="steve unger"
        )
        s.add(ext)
        await s.flush()
        await s.commit()
        return h.id, ext.id


async def _label_state(factory, hearing_id):
    from sqlalchemy import select

    from legtrack_media.models import SpeakerReviewQueue, TranscriptSegment

    async with factory() as s:
        segs = (
            await s.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing_id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars().all()
        rows = (
            await s.execute(
                select(SpeakerReviewQueue).where(
                    SpeakerReviewQueue.hearing_id == hearing_id
                )
            )
        ).scalars().all()
        return list(segs), list(rows)


async def test_reassign_whole_label_creates_row_and_reattributes(client):
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    # No diarization-label queue row exists; the endpoint must create one and
    # reassign the WHOLE label (no segment_indices given).
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={"diarization_label": "E", "external_speaker_id": str(ext_id)},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["segments_assigned"] == 3  # whole label re-attributed

    segs, rows = await _label_state(factory, hid)
    assert all(s.source_method == "manual" for s in segs)  # voice_match → manual
    # The external identity is recorded ON the segment now (not just the voice
    # profile) — so it can be shown by name and auto-attributed by re-match.
    assert all(s.external_speaker_id == ext_id for s in segs)
    assert all(s.legislator_id is None for s in segs)
    assert len(rows) == 1  # a review-queue row was backfilled for the label


async def test_reassign_external_shows_name_in_admin_review(client):
    # End-to-end: after reassigning to an external speaker, the ADMIN review read
    # surfaces the external's name via speaker_display_name (the field the
    # correction rig prefers), not a bare diarization label. This moved off the
    # public transcript with story 1.3 — /admin is now the only surface that
    # serves speaker identity, and it is the surface that produces it.
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={"diarization_label": "E", "external_speaker_id": str(ext_id)},
    )
    assert resp.status_code == 200, resp.text

    rv = await c.get(f"{BASE}/hearings/{hid}/review")
    assert rv.status_code == 200, rv.text
    segs = rv.json()["segments"]
    assert segs, "expected review segments"
    assert all(s["external_speaker_id"] == str(ext_id) for s in segs)
    assert all(s["speaker_display_name"] == "Steve Unger" for s in segs)
    assert all(s["legislator_name"] is None for s in segs)


async def test_reassign_external_publishes_a_verified_name(client):
    # D16b (2026-10-19): an operator's reassignment is a person's verdict, so
    # the public transcript now carries the name, marked verified, in the one
    # published `speaker` field. Nothing else about identity is served: no
    # external speaker id, no source method, no confidence.
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={"diarization_label": "E", "external_speaker_id": str(ext_id)},
    )
    assert resp.status_code == 200, resp.text

    tx = await c.get(f"/api/modules/media/hearings/{hid}/transcript")
    assert tx.status_code == 200, tx.text
    segs = tx.json()["segments"]
    assert segs, "expected transcript segments"
    for s in segs:
        assert set(s) == {
            "idx",
            "start_ms",
            "end_ms",
            "text",
            "diarization_label",
            "words",
            "speaker",
        }
        assert s["speaker"] == {"name": "Steve Unger", "legislator_id": None, "verified": True, "verification_source": "human"}
    assert str(ext_id) not in tx.text


async def test_reassign_subset_touches_only_those_segments(client):
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={
            "diarization_label": "E",
            "external_speaker_id": str(ext_id),
            "segment_indices": [1],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["segments_assigned"] == 1

    segs, _ = await _label_state(factory, hid)
    by_idx = {s.idx: s for s in segs}
    assert by_idx[1].source_method == "manual"  # the picked line reassigned
    assert by_idx[0].source_method == "voice_match"  # others untouched
    assert by_idx[2].source_method == "voice_match"


async def test_reassign_unknown_label_404(client):
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={"diarization_label": "ZZZ", "external_speaker_id": str(ext_id)},
    )
    assert resp.status_code == 404, resp.text


async def _clip_count(factory, hearing_id):
    from sqlalchemy import func, select

    from legtrack_media.models import VoiceEnrollmentClip

    async with factory() as s:
        return (
            await s.execute(
                select(func.count())
                .select_from(VoiceEnrollmentClip)
                .where(VoiceEnrollmentClip.hearing_id == hearing_id)
            )
        ).scalar_one()


async def test_reassign_enrolls_voiceprint_in_background(client):
    # The whole point of "trickle everywhere": a reassign re-attributes instantly
    # AND enrolls the corrected voice into the profile (in the background) so the
    # voiceprint improves and the worker's re-match sweep can propagate it.
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={"diarization_label": "E", "external_speaker_id": str(ext_id)},
    )
    assert resp.status_code == 200, resp.text
    segs, _ = await _label_state(factory, hid)
    assert all(s.source_method == "manual" for s in segs)  # instant re-attribute
    assert await _clip_count(factory, hid) > 0  # voiceprint enrolled in background


async def test_reassign_enroll_false_skips_voiceprint(client):
    # enroll=False → fix this transcript only; don't touch the voiceprint.
    c, factory = client
    hid, ext_id = await _seed_voice_matched(factory)
    resp = await c.post(
        f"{BASE}/hearings/{hid}/reassign-label",
        json={"diarization_label": "E", "external_speaker_id": str(ext_id), "enroll": False},
    )
    assert resp.status_code == 200, resp.text
    segs, _ = await _label_state(factory, hid)
    assert all(s.source_method == "manual" for s in segs)  # still re-attributed
    assert await _clip_count(factory, hid) == 0  # but no enrollment
