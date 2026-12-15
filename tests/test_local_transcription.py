"""The local-transcription runner with `--host local` (no SSH, no DB)."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from legtrack_media import local_transcription as lt


def _hearing() -> SimpleNamespace:
    return SimpleNamespace(id=uuid.uuid4(), audio_url="https://example.invalid/a.mp3")


async def test_local_host_reuses_an_existing_output(tmp_path, monkeypatch):
    h = _hearing()
    result = {"utterances": [{"speaker": "A", "start": 0, "end": 1000, "text": "Call to order."}],
              "meta": {"host": "asr-worker"}}
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / f"{h.id}.json").write_text(json.dumps(result))
    monkeypatch.setattr(lt, "REMOTE_DIR", str(tmp_path))
    assert await lt.remote_transcribe(lt.LOCAL_HOST, h) == result
    assert (tmp_path / "logs").is_dir()


async def test_local_host_failure_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "REMOTE_DIR", str(tmp_path))  # no .venv here, so the ASR command fails
    with pytest.raises(RuntimeError, match="local command failed"):
        await lt.remote_transcribe(lt.LOCAL_HOST, _hearing())


class _Counts:
    """Fake session: answers the refusal checks' COUNT queries in order."""

    def __init__(self, *counts):
        self.counts = list(counts)

    async def execute(self, _stmt, _params=None):
        n = self.counts.pop(0)
        return SimpleNamespace(scalar_one=lambda: n)


async def test_retranscribe_refuses_human_verdicts_and_in_flight_hearings():
    def h(status="matched", aai=None):
        return SimpleNamespace(id=uuid.uuid4(), ingest_status=status, assemblyai_transcript_id=aai)

    assert await lt.retranscribe_refusal(_Counts(0, 0, 0, 0, 0), h()) is None
    assert await lt.retranscribe_refusal(_Counts(3, 0), h()) == "human_labels (3 segments)"
    assert await lt.retranscribe_refusal(_Counts(0, 0, 1), h()) == "speaker_confirmations (1)"
    assert await lt.retranscribe_refusal(_Counts(0, 0, 0, 0, 4), h()) == "entity_reviews (4)"
    assert await lt.retranscribe_refusal(_Counts(0, 2), h()) == "enrollment_clips (2)"
    assert await lt.retranscribe_refusal(_Counts(), h(aai="abc")) == "assemblyai_transcript"
    assert await lt.retranscribe_refusal(_Counts(), h("transcribing")) == "in_flight (transcribing)"
    assert await lt.retranscribe_refusal(_Counts(), h("downloaded")) == "in_flight (downloaded)"


def test_resolver_verdicts_are_redone_not_refused():
    refuse = dict(lt.HUMAN_REVIEW_SQL)["entity_reviews"]
    assert "NOT LIKE 'auto:%'" in refuse
    assert any("entity_review_queue" in q and "LIKE 'auto:%'" in q for q in lt.DERIVED_SQL)


class _Rows:
    """Fake session: every SELECT returns the same JSON rows."""

    def __init__(self, rows):
        self.rows = rows
        self.tables = []

    async def execute(self, stmt, _params=None):
        self.tables.append(str(stmt).split(" FROM ")[1].split()[0])
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [json.dumps(r) for r in self.rows]))


async def test_retranscribe_backup_saves_every_segment_keyed_table_and_the_flags(tmp_path):
    h = SimpleNamespace(id=uuid.uuid4(), ingest_status="matched", post_processing_flags={"chapter_count": 4})
    db = _Rows([{"idx": 0, "text": "Call to order."}])
    path = await lt.backup_rows(db, h, str(tmp_path))
    saved = json.loads(path.read_text())
    assert tuple(db.tables) == lt.BACKUP_TABLES
    assert saved["hearing_id"] == str(h.id)
    assert saved["post_processing_flags"] == {"chapter_count": 4}
    assert saved["transcript_segments"] == [{"idx": 0, "text": "Call to order."}]


async def test_restore_refuses_a_backup_of_another_hearing():
    backup = {"hearing_id": str(uuid.uuid4()), "transcript_segments": []}
    assert await lt.restore(uuid.uuid4(), backup) == "refused: backup is for another hearing"


async def test_persist_recovers_failed_batch_fallback(monkeypatch):
    from contextlib import asynccontextmanager

    hid = uuid.uuid4()
    hearing = SimpleNamespace(
        id=hid,
        ingest_status="failed",
        assemblyai_transcript_id="dead-aai-job",
        ingest_error="Audio too long",
        post_processing_flags={
            "live": {"status": "pending"},
            "live_provisional": {"clock": "live_capture"},
            "assemblyai_job": {"webhook_status": "error"},
        },
    )
    updates = []

    class _FakeDb:
        async def execute(self, stmt, params=None):
            sql = str(stmt)
            if sql.startswith("SELECT"):
                return SimpleNamespace(scalar_one=lambda: hearing)
            if sql.startswith("UPDATE"):
                updates.append(stmt.compile().params)
            return SimpleNamespace()

    @asynccontextmanager
    async def _fake_scope():
        yield _FakeDb()

    async def _fake_passes(h, db):
        return dict(h.post_processing_flags or {})

    async def _fake_stage(*args, **kwargs):
        return True

    monkeypatch.setattr(lt, "session_scope", _fake_scope)
    monkeypatch.setattr(lt, "run_post_transcription_passes", _fake_passes)
    monkeypatch.setattr(lt.stages, "record", _fake_stage)

    result = {
        "duration": 60.0,
        "utterances": [{"speaker": "A", "start": 0, "end": 1000, "text": "Call to order."}],
        "meta": {"asr": "whisper", "turns": "pyannote", "host": "modal", "speakers": 1},
    }
    outcome = await lt.persist(hid, result, provider="live", flags_extra={"live": {"status": "used"}})
    assert outcome == "transcribed"
    first_update = updates[0]
    assert first_update["ingest_status"] == "transcribing"
    assert first_update["assemblyai_transcript_id"] is None
    assert first_update["ingest_error"] is None
    assert "assemblyai_job" not in first_update["post_processing_flags"]
    assert "live_provisional" not in first_update["post_processing_flags"]


def test_hearing_ready_payload_allows_video_first_audio_pending():
    from legtrack_media.api.internal import HearingReadyPayload

    # Default assemblyai without audio_url still fails closed.
    with pytest.raises(ValueError, match="audio_url is required"):
        HearingReadyPayload(arkleg_hearing_id="h1", video_url="https://cdn.example/v.mp4")

    # Explicit video-first fast path passes validation.
    p = HearingReadyPayload(arkleg_hearing_id="h1", video_url="https://cdn.example/v.mp4", audio_pending=True)
    assert p.audio_url is None and p.audio_pending is True
