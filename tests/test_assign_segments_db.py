"""DB-integration test for assign-segments `enroll_only_indices`.

The one-clip Confirm loop attributes the whole cluster to an identity but enrolls
ONLY the vetted clean turn into the voiceprint. This test pins that split: all
segments get attributed, but only the enroll subset becomes enrollment clips.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres). The ECAPA
extractor is monkeypatched so no audio is fetched.

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_assign_segments_db.py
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

    # ECAPA extractor stub — FAITHFUL to the real min_embeddings gate: one
    # embedding per segment, but the label is dropped when it has fewer than
    # `min_embeddings`. assign_segments calls with min_embeddings=1, so a single
    # vetted clean turn must still enroll (the bug the review caught was the
    # default =2 gate silently dropping it).
    def fake_extract(clip_url, seg_dicts, *, min_embeddings=2, **_):
        label = seg_dicts[0]["speaker"] if seg_dicts else "X"
        embs = [_vec(i + 1) for i in range(len(seg_dicts))]
        return {label: embs} if len(embs) >= min_embeddings else {}

    monkeypatch.setattr(admin_mod, "extract_speaker_embeddings_from_url", fake_extract)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


async def _seed(factory):
    from legtrack_media.models import (
        ExternalSpeaker,
        Hearing,
        SpeakerReviewQueue,
        TranscriptSegment,
    )

    async with factory() as s:
        h = Hearing(arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="matched")
        s.add(h)
        await s.flush()
        # Four segments under label X, all unattributed.
        for i in range(4):
            s.add(
                TranscriptSegment(
                    hearing_id=h.id, idx=i, diarization_label="X",
                    start_ms=i * 10_000, end_ms=i * 10_000 + 8_000,
                    text=f"seg {i}", source_method="unknown",
                )
            )
        ext = ExternalSpeaker(
            display_name="Dr. Scott", display_name_normalized="dr. scott"
        )
        s.add(ext)
        item = SpeakerReviewQueue(
            hearing_id=h.id, diarization_label="X", status="pending",
            clip_url="https://example.test/clip.mp4", candidates=[],
        )
        s.add(item)
        await s.flush()
        await s.commit()
        return item.id, ext.id


async def _counts(factory, hearing_label="X"):
    from sqlalchemy import func, select

    from legtrack_media.models import TranscriptSegment, VoiceEnrollmentClip

    async with factory() as s:
        attributed = (
            await s.execute(
                select(func.count())
                .select_from(TranscriptSegment)
                .where(TranscriptSegment.source_method == "manual")
            )
        ).scalar_one()
        clips = (
            await s.execute(select(func.count()).select_from(VoiceEnrollmentClip))
        ).scalar_one()
        return attributed, clips


async def test_enroll_only_subset_attributes_all_but_enrolls_subset(client):
    c, factory = client
    item_id, ext_id = await _seed(factory)
    # Attribute the whole cluster (all 4) but enroll only 2 (the "clean turn").
    resp = await c.post(
        f"{BASE}/review/{item_id}/assign-segments",
        json={
            "segment_indices": [0, 1, 2, 3],
            "enroll_only_indices": [0, 1],
            "external_speaker_id": str(ext_id),
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["segments_assigned"] == 4  # whole cluster labeled
    assert body["enrolled_clips"] == 2  # only the vetted clean turn taught it
    assert body["queue_resolved"] is True  # nothing left unknown

    attributed, clips = await _counts(factory)
    assert attributed == 4
    assert clips == 2


async def test_confirm_single_clean_turn_enrolls_one_clip(client):
    # The one-clip Confirm loop: attribute the whole cluster, enroll ONLY the
    # single vetted clean turn. Must enroll exactly 1 clip (regression guard for
    # the MIN_EMBEDDINGS_PER_SPEAKER=2 gate that silently dropped the lone clip).
    c, factory = client
    item_id, ext_id = await _seed(factory)
    resp = await c.post(
        f"{BASE}/review/{item_id}/assign-segments",
        json={
            "segment_indices": [0, 1, 2, 3],
            "enroll_only_indices": [2],  # one clean turn
            "external_speaker_id": str(ext_id),
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["segments_assigned"] == 4
    assert body["enrolled_clips"] == 1  # the lone clean turn DID enroll
    assert body["queue_resolved"] is True

    attributed, clips = await _counts(factory)
    assert attributed == 4
    assert clips == 1


async def test_enroll_only_none_enrolls_everything(client):
    c, factory = client
    item_id, ext_id = await _seed(factory)
    # No enroll_only_indices → split-mode behavior: enroll all attributed.
    resp = await c.post(
        f"{BASE}/review/{item_id}/assign-segments",
        json={"segment_indices": [0, 1, 2, 3], "external_speaker_id": str(ext_id)},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["segments_assigned"] == 4
    assert body["enrolled_clips"] == 4

    attributed, clips = await _counts(factory)
    assert attributed == 4
    assert clips == 4
