"""DB-integration tests for the sub-segment split endpoint (#29).

One diarized segment containing two voices gets cut at a word boundary; one
half is reassigned. These tests pin: idx renumbering (segments + idx
references), half attribution/inheritance, the interpolated boundary, turn
rebuild, enrollment hygiene (bled clip cleanup + NO new enrollment), and the
validation guards.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_segment_split_db.py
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

LEG_ID = uuid.uuid4()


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

    # correct_name resolution fuzzy-matches legislators via the platform DB;
    # keep the test hermetic.
    async def fake_search(_name, limit=1):
        return []

    monkeypatch.setattr(admin_mod, "search_legislators", fake_search)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


async def _seed(factory):
    """3 segments under label 'S' attributed to a legislator by voice match,
    plus a later segment with an entity-review row and an enrollment clip —
    the idx-reference shift cases."""
    from legtrack_media.models import (
        EntityReviewQueue,
        Hearing,
        TranscriptSegment,
        VoiceEnrollmentClip,
        VoiceProfile,
    )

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
                    hearing_id=h.id, idx=i, diarization_label="S",
                    start_ms=i * 10_000, end_ms=i * 10_000 + 10_000,
                    text=f"hello there segment {i}", source_method="voice_match",
                    legislator_id=LEG_ID, confidence=0.91,
                )
            )
        profile = VoiceProfile(
            speaker_kind="legislator", legislator_id=LEG_ID,
            centroid=_vec(1.0), sample_count=2,
        )
        s.add(profile)
        await s.flush()
        # A clip enrolled from segment idx 1 (the one we split — bled audio)
        # and one from idx 2 (idx-shift case).
        for i in (1, 2):
            s.add(
                VoiceEnrollmentClip(
                    voice_profile_id=profile.id, hearing_id=h.id,
                    segment_idx=i, start_ms=i * 10_000, end_ms=i * 10_000 + 10_000,
                    embedding=_vec(float(i)), confirmed_by="seed@test",
                )
            )
        s.add(
            EntityReviewQueue(
                hearing_id=h.id, segment_idx=2, raw_token="Act 123",
                status="pending",
            )
        )
        await s.commit()
        return h.id, profile.id


async def _segments(factory, hearing_id):
    from sqlalchemy import select

    from legtrack_media.models import TranscriptSegment

    async with factory() as s:
        return list(
            (
                await s.execute(
                    select(TranscriptSegment)
                    .where(TranscriptSegment.hearing_id == hearing_id)
                    .order_by(TranscriptSegment.idx)
                )
            ).scalars().all()
        )


async def test_split_reassign_second_half(client):
    c, factory = client
    hearing_id, profile_id = await _seed(factory)

    text = "hello there segment 1"  # len 21
    offset = text.index("segment")  # 12 — "hello there " | "segment 1"
    resp = await c.post(
        f"{BASE}/hearings/{hearing_id}/segments/1/split",
        json={
            "split_offset": offset,
            "reassign": "second",
            "expected_text": text,
            "correct_name": "Jane Witness",
            "speaker_kind": "witness",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["first_idx"] == 1 and body["second_idx"] == 2
    # Proportional interpolation: 10000 + round(10000 * 12/21) = 15714
    assert body["split_ms"] == 10_000 + round(10_000 * offset / len(text))
    # The bled segment's enrolled clip is purged.
    assert body["clips_cleaned"] == 1

    segs = await _segments(factory, hearing_id)
    assert [s.idx for s in segs] == [0, 1, 2, 3]

    first, second, shifted = segs[1], segs[2], segs[3]
    # First half keeps the original attribution.
    assert first.text == "hello there"
    assert first.end_ms == body["split_ms"]
    assert first.legislator_id == LEG_ID
    assert first.source_method == "voice_match"
    # Second half is the reassigned external speaker.
    assert second.text == "segment 1"
    assert second.start_ms == body["split_ms"]
    assert second.end_ms == 20_000
    assert second.diarization_label == "S"
    assert second.legislator_id is None
    assert second.external_speaker_id is not None
    assert second.source_method == "manual"
    assert second.evidence["sub_segment_split"]["source_idx"] == 1
    # The old idx-2 segment shifted to 3, untouched otherwise.
    assert shifted.text == "hello there segment 2"

    from sqlalchemy import select

    from legtrack_media.models import (
        EntityReviewQueue,
        HearingWitness,
        SpeakerConfirmation,
        TranscriptTurn,
        VoiceEnrollmentClip,
    )

    async with factory() as s:
        # idx references shifted with the segments.
        entity_rows = (await s.execute(select(EntityReviewQueue))).scalars().all()
        assert [r.segment_idx for r in entity_rows] == [3]
        clips = (await s.execute(select(VoiceEnrollmentClip))).scalars().all()
        assert [c2.segment_idx for c2 in clips] == [3]  # idx-1 clip deleted, idx-2 shifted
        # NO new enrollment from either split half.
        assert all(c2.start_ms != body["split_ms"] for c2 in clips)
        # Turns rebuilt over the post-split segments.
        turns = (await s.execute(select(TranscriptTurn))).scalars().all()
        assert sum(t.utterance_count for t in turns) == 4
        # Audit row.
        conf = (
            await s.execute(select(SpeakerConfirmation))
        ).scalars().one()
        assert conf.action == "split"
        assert conf.detail["kind"] == "sub_segment"
        assert conf.detail["reassign"] == "second"
        assert conf.detail["clips_cleaned"] == 1
        # witness kind → operator-sourced hearing_witnesses row.
        wit = (await s.execute(select(HearingWitness))).scalars().one()
        assert wit.name == "Jane Witness" and wit.source == "operator"


async def test_split_reassign_first_half(client):
    c, factory = client
    hearing_id, _ = await _seed(factory)

    text = "hello there segment 0"
    other_leg = uuid.uuid4()
    resp = await c.post(
        f"{BASE}/hearings/{hearing_id}/segments/0/split",
        json={
            "split_offset": text.index("there"),
            "reassign": "first",
            "legislator_id": str(other_leg),
        },
    )
    assert resp.status_code == 200, resp.text

    segs = await _segments(factory, hearing_id)
    assert [s.idx for s in segs] == [0, 1, 2, 3]
    first, second = segs[0], segs[1]
    # First half got the new identity; second half inherited the original.
    assert first.text == "hello"
    assert first.legislator_id == other_leg
    assert first.source_method == "manual"
    assert second.text == "there segment 0"
    assert second.legislator_id == LEG_ID
    assert second.source_method == "voice_match"
    assert second.confidence == pytest.approx(0.91)


async def test_split_validation_guards(client):
    c, factory = client
    hearing_id, _ = await _seed(factory)
    url = f"{BASE}/hearings/{hearing_id}/segments/1/split"
    base = {"reassign": "second", "legislator_id": str(uuid.uuid4())}

    # Offset past the end of the text.
    resp = await c.post(url, json={**base, "split_offset": 999})
    assert resp.status_code == 400

    # Offset 0 (empty first half) is rejected at the schema layer.
    resp = await c.post(url, json={**base, "split_offset": 0})
    assert resp.status_code == 422

    # Stale text guard.
    resp = await c.post(
        f"{BASE}/hearings/{hearing_id}/segments/0/split",
        json={**base, "split_offset": 5, "expected_text": "something else entirely"},
    )
    assert resp.status_code == 409

    # Unknown segment.
    resp = await c.post(
        f"{BASE}/hearings/{hearing_id}/segments/99/split",
        json={**base, "split_offset": 5},
    )
    assert resp.status_code == 404
