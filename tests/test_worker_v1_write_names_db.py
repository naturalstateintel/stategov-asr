"""TAL-37: v1 label-level voice matching writes no names unless V1_WRITE_NAMES.

With a trusted profile that clearly matches a label, the worker either writes
'voice_match' names (flag on, the old behaviour) or leaves the segments
'unknown' and puts the match on the label's review row as a candidate (flag
off, the default). A label whose segments are all human verdicts gets no review
row either way.
"""

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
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
from legtrack_media.speakers.embeddings import EMBEDDING_DIM

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")


def _vec(*nonzero):
    v = [0.0] * EMBEDDING_DIM
    for i, x in enumerate(nonzero):
        v[i] = float(x)
    return v


class HeadClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def head(self, url):
        return httpx.Response(200, request=httpx.Request("HEAD", url))


def _settings(v1_write_names):
    return SimpleNamespace(
        voice_require_verified_profiles=True,
        voice_match_threshold=0.82,
        voice_match_margin=0.0,
        evidence_pass_mode="off",
        evidence_attribute_mode="off",
        v1_write_names=v1_write_names,
    )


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
    # Label A and label B both sound exactly like the enrolled legislator.
    monkeypatch.setattr(
        worker,
        "extract_speaker_embeddings_from_url",
        Mock(return_value={"A": [_vec(1.0, 0.0)] * 2, "B": [_vec(1.0, 0.0)] * 2}),
    )
    leg_id, manual_id, profile_id = uuid4(), uuid4(), uuid4()
    async with scope() as db:
        hearing = Hearing(
            id=uuid4(),
            audio_url="https://example.invalid/audio.mp3",
            ingest_status="transcribing",
        )
        db.add(hearing)
        db.add(VoiceProfile(
            id=profile_id, speaker_kind="legislator", legislator_id=leg_id,
            centroid=_vec(1.0, 0.0), sample_count=5,
            identity_verified_at=datetime.now(timezone.utc),
        ))
        await db.flush()
        db.add_all([
            TranscriptSegment(
                hearing_id=hearing.id, idx=i, start_ms=i * 2000, end_ms=i * 2000 + 1000,
                text="Synthetic transcript", diarization_label=label,
                source_method="manual" if label == "B" else "unknown",
                legislator_id=manual_id if label == "B" else None,
            )
            for i, label in enumerate(["A", "A", "B"])
        ])
    try:
        yield engine, hearing, leg_id, manual_id, profile_id
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


async def test_flag_off_writes_no_name_and_queues_candidate(setup, monkeypatch):
    engine, h, _leg_id, manual_id, profile_id = setup
    monkeypatch.setattr(worker, "get_settings", lambda: _settings(False))
    assert await worker.process_one_hearing(h) == "ok"
    async with AsyncSession(engine) as db:
        segs = list(
            (await db.execute(select(TranscriptSegment).order_by(TranscriptSegment.idx))).scalars()
        )
        assert [s.source_method for s in segs] == ["unknown", "unknown", "manual"]
        assert segs[0].legislator_id is None and segs[1].legislator_id is None
        assert segs[2].legislator_id == manual_id
        rows = list((await db.execute(select(SpeakerReviewQueue))).scalars())
        # B is all human verdicts: no review row, as before.
        assert [r.diarization_label for r in rows] == ["A"]
        assert rows[0].status == "pending"
        assert rows[0].candidates[0]["voice_profile_id"] == str(profile_id)


async def test_flag_on_keeps_old_v1_write(setup, monkeypatch):
    engine, h, leg_id, manual_id, _profile_id = setup
    monkeypatch.setattr(worker, "get_settings", lambda: _settings(True))
    assert await worker.process_one_hearing(h) == "ok"
    async with AsyncSession(engine) as db:
        segs = list(
            (await db.execute(select(TranscriptSegment).order_by(TranscriptSegment.idx))).scalars()
        )
        assert [s.source_method for s in segs] == ["voice_match", "voice_match", "manual"]
        assert segs[0].legislator_id == leg_id
        assert segs[2].legislator_id == manual_id
        rows = list((await db.execute(select(SpeakerReviewQueue))).scalars())
        assert rows == []
