"""Completed ASR remains usable when identity profiles are not yet trusted."""

import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from legtrack_media import worker
from legtrack_media.db import Base
from legtrack_media.models import Hearing, SpeakerReviewQueue, TranscriptSegment, VoiceProfile

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")


class HeadClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def head(self, url):
        return httpx.Response(200, request=httpx.Request("HEAD", url))


@pytest.fixture
async def setup(monkeypatch):
    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def scope():
        async with AsyncSession(engine, expire_on_commit=False) as db:
            yield db
            await db.commit()

    monkeypatch.setattr(worker, "session_scope", scope)
    monkeypatch.setattr(worker.httpx, "AsyncClient", HeadClient)
    monkeypatch.setattr(worker, "rebuild_turns_for_hearing", AsyncMock())
    extract = Mock(
        side_effect=AssertionError("No embeddings or identity inference without trusted profiles")
    )
    monkeypatch.setattr(worker, "extract_speaker_embeddings_from_url", extract)
    monkeypatch.setattr(
        worker,
        "get_settings",
        lambda: SimpleNamespace(
            voice_require_verified_profiles=True,
            voice_match_threshold=0.82,
            voice_match_margin=0.3,
            evidence_pass_mode="off",
            evidence_attribute_mode="off",
        ),
    )
    manual_id = uuid4()
    async with scope() as db:
        hearing = Hearing(
            id=uuid4(),
            audio_url="https://example.invalid/audio.mp3",
            ingest_status="transcribing",
            post_processing_flags={"sentinel": True},
        )
        db.add(hearing)
        db.add(VoiceProfile(legislator_id=uuid4(), centroid=[1.0, 0.0], identity_verified_at=None))
        await db.flush()
        db.add_all(
            [
                TranscriptSegment(
                    hearing_id=hearing.id,
                    idx=i,
                    start_ms=i * 2000,
                    end_ms=i * 2000 + 1000,
                    text="Synthetic transcript",
                    diarization_label=label,
                    source_method="manual" if label == "B" else "unknown",
                    legislator_id=manual_id if label == "B" else None,
                )
                for i, label in enumerate(["A", "B", "C"])
            ]
        )
    try:
        yield engine, hearing, manual_id, extract
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


async def test_ready_without_trusted_profiles_preserves_manual_data(setup):
    engine, h, manual_id, extract = setup
    assert await worker.process_one_hearing(h) == "ok"
    extract.assert_not_called()
    async with AsyncSession(engine) as db:
        current = await db.get(Hearing, h.id)
        assert current.ingest_status == "matched"
        assert current.post_processing_flags["sentinel"] is True
        assert (
            current.post_processing_flags["speaker_attribution"]["reason"] == "no_trusted_profiles"
        )
        rows = list((await db.execute(select(SpeakerReviewQueue))).scalars())
        assert {r.diarization_label for r in rows} == {"A", "C"}
        assert all(
            r.status == "pending" and r.candidates == [] and r.embeddings == [] for r in rows
        )
        segments = list(
            (await db.execute(select(TranscriptSegment).order_by(TranscriptSegment.idx))).scalars()
        )
        assert segments[1].source_method == "manual" and segments[1].legislator_id == manual_id
        assert segments[0].legislator_id is None and segments[2].legislator_id is None


async def test_no_profile_retry_keeps_rejections_and_resolved_history(setup):
    engine, h, _manual_id, extract = setup
    await worker.process_one_hearing(h)
    rejected = str(uuid4())
    async with AsyncSession(engine) as db:
        rows = list((await db.execute(select(SpeakerReviewQueue))).scalars())
        for row in rows:
            if row.diarization_label == "A":
                row.rejected_profile_ids = [rejected]
            else:
                row.status = "resolved"
                row.resolved_by = "synthetic-operator"
        ids = {r.id for r in rows}
        await db.commit()
    await worker.process_one_hearing(h)
    async with AsyncSession(engine) as db:
        rows = list((await db.execute(select(SpeakerReviewQueue))).scalars())
        assert {r.id for r in rows} == ids
        assert next(r for r in rows if r.diarization_label == "A").rejected_profile_ids == [
            rejected
        ]
        assert next(r for r in rows if r.diarization_label == "C").status == "resolved"
    extract.assert_not_called()


async def test_no_profile_readiness_never_enables_live_text_naming(setup, monkeypatch):
    _engine, h, _manual_id, _extract = setup
    monkeypatch.setattr(
        worker,
        "get_settings",
        lambda: SimpleNamespace(
            voice_require_verified_profiles=True,
            voice_match_threshold=0.82,
            voice_match_margin=0.3,
            evidence_pass_mode="live",
            evidence_attribute_mode="live",
            evidence_unverified_confidence=0.35,
        ),
    )
    monkeypatch.setattr(worker, "get_legislators", AsyncMock(return_value=[]))
    evidence = AsyncMock(return_value={"suggested": 0})
    monkeypatch.setattr(worker, "run_evidence_pass", evidence)
    assert await worker.process_one_hearing(h) == "ok"
    assert evidence.call_args.kwargs["attribute_mode"] == "shadow"
