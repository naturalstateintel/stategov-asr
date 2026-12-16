"""Transcription queue hardening (audit 2026-10-18).

The worker used to take only the oldest `downloaded` hearing, so one job that
stayed queued, errored on poll or returned an unknown status stalled the whole
queue forever, and a billing refusal permanently failed every hearing it
touched. These tests pin the fixed behavior against a real Postgres with a fake
AssemblyAI client:

  * a stuck/slow/erroring job holds only its own slot; later hearings submit
  * at most `assemblyai_max_inflight` jobs run at once
  * a job past the timeout is re-submitted once, then failed (retryable)
  * billing/auth/quota refusals leave hearings `downloaded`, pause submits for
    a cool-off and log ONE error line naming the cause, with no secrets

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from legtrack_media import worker
from legtrack_media.db import Base
from legtrack_media.models import Hearing, TranscriptSegment
from legtrack_media.transcription import (
    AUTH_BLOCKED,
    BILLING_BLOCKED,
    AssemblyAIBlockedError,
    AssemblyAIError,
)

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")

SECRET_KEY = "sk-private-test-key"


class FakeAAI:
    """Stands in for AssemblyAIClient. `jobs` maps transcript id → fetch result
    (a dict, or an exception to raise). `submit_error` makes submit raise."""

    jobs: dict = {}
    submitted: list[str] = []
    submit_error: Exception | None = None
    key_seen: list[str] = []

    def __init__(self, api_key: str):
        FakeAAI.key_seen.append(api_key)
        if not api_key:
            raise AssemblyAIBlockedError("ASSEMBLYAI_API_KEY not set", cause=AUTH_BLOCKED)

    async def submit(self, audio_url, *, speakers_expected=None, word_boost=None, speech_model=None):
        if FakeAAI.submit_error is not None:
            raise FakeAAI.submit_error
        tid = f"job-{len(FakeAAI.submitted) + 1}"
        FakeAAI.submitted.append(audio_url)
        FakeAAI.jobs[tid] = {"status": "queued"}
        return tid

    async def fetch(self, transcript_id):
        result = FakeAAI.jobs.get(transcript_id, {"status": "queued"})
        if isinstance(result, Exception):
            raise result
        return result


def _settings(**over):
    base = dict(
        assemblyai_api_key=SECRET_KEY,
        assemblyai_word_boost=False,
        assemblyai_max_inflight=3,
        assemblyai_job_timeout_minutes=180,
        assemblyai_timeout_resubmits=1,
        assemblyai_block_cooloff_minutes=30,
    )
    base.update(over)
    return SimpleNamespace(**base)


@pytest.fixture
async def scope(monkeypatch):
    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def _scope():
        async with AsyncSession(engine, expire_on_commit=False) as db:
            yield db
            await db.commit()

    FakeAAI.jobs, FakeAAI.submitted, FakeAAI.submit_error, FakeAAI.key_seen = {}, [], None, []
    monkeypatch.setattr(worker, "session_scope", _scope)
    monkeypatch.setattr(worker, "AssemblyAIClient", FakeAAI)
    monkeypatch.setattr(worker, "get_settings", lambda: _settings())
    monkeypatch.setattr(worker, "_aai_blocked_until_monotonic", None)
    monkeypatch.setattr(worker, "run_post_transcription_passes", AsyncMock(return_value={}))
    try:
        yield _scope
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


async def _add(scope, *, minutes_ago: int, tid: str | None = None, flags=None, **kw):
    """Seed a `downloaded` hearing; ingest_status_at orders the queue."""
    h = Hearing(
        id=uuid4(),
        arkleg_hearing_id=f"h-{uuid4()}",
        audio_url=f"https://cdn.example/{uuid4()}.mp3",
        ingest_status="downloaded",
        ingest_status_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
        assemblyai_transcript_id=tid,
        post_processing_flags=flags or {},
        **kw,
    )
    async with scope() as db:
        db.add(h)
    return h.id


async def _get(scope, hid) -> Hearing:
    async with scope() as db:
        return (await db.execute(select(Hearing).where(Hearing.id == hid))).scalar_one()


def _job(minutes_ago: int, **extra) -> dict:
    ts = (datetime.now(UTC) - timedelta(minutes=minutes_ago)).isoformat()
    return {"assemblyai_job": {"submitted_at": ts, **extra}}


# ---------------------------------------------------------------------------
# Head-of-line blocking + bounded concurrency
# ---------------------------------------------------------------------------


async def test_stuck_oldest_job_does_not_block_later_hearings(scope):
    stuck = await _add(scope, minutes_ago=600, tid="stuck", flags=_job(30))
    later = [await _add(scope, minutes_ago=m) for m in (60, 50)]
    FakeAAI.jobs["stuck"] = {"status": "queued"}

    outcomes = await worker.transcription_leg()

    assert outcomes == ["in_progress", "submitted", "submitted"]
    for hid in later:
        assert (await _get(scope, hid)).assemblyai_transcript_id is not None
    row = await _get(scope, stuck)
    assert (row.ingest_status, row.assemblyai_transcript_id) == ("downloaded", "stuck")


async def test_inflight_jobs_are_bounded(scope):
    ids = [await _add(scope, minutes_ago=100 - i) for i in range(5)]

    await worker.transcription_leg()
    assert len(FakeAAI.submitted) == 3  # max_inflight
    # Oldest three took the slots.
    rows = [await _get(scope, hid) for hid in ids]
    assert [r.assemblyai_transcript_id is not None for r in rows] == [True] * 3 + [False] * 2

    # Next cycle: all three still processing, so nothing new is submitted and
    # each in-flight job is polled exactly once.
    outcomes = await worker.transcription_leg()
    assert outcomes == ["in_progress"] * 3
    assert len(FakeAAI.submitted) == 3


async def test_poll_error_does_not_block_others_until_timeout(scope):
    flaky = await _add(scope, minutes_ago=600, tid="flaky", flags=_job(10))
    other = await _add(scope, minutes_ago=60)
    FakeAAI.jobs["flaky"] = httpx.ConnectError("boom")

    outcomes = await worker.transcription_leg()

    assert outcomes == ["poll_error", "submitted"]
    assert (await _get(scope, other)).assemblyai_transcript_id is not None
    assert (await _get(scope, flaky)).assemblyai_transcript_id == "flaky"


async def test_superseded_rows_never_enter_the_queue(scope):
    canonical = await _add(scope, minutes_ago=10)
    shadow = await _add(scope, minutes_ago=600, superseded_by_hearing_id=canonical)

    await worker.transcription_leg()

    assert (await _get(scope, shadow)).assemblyai_transcript_id is None
    assert (await _get(scope, canonical)).assemblyai_transcript_id is not None


async def test_submit_records_submit_time_and_keeps_other_flags(scope):
    hid = await _add(scope, minutes_ago=5, flags={"sentinel": True})
    await worker.transcription_leg()
    flags = (await _get(scope, hid)).post_processing_flags
    assert flags["sentinel"] is True
    assert worker._parse_ts(flags["assemblyai_job"]["submitted_at"]) is not None


# ---------------------------------------------------------------------------
# Job timeout: re-submit once, then fail (retryable)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fetch_result, reason",
    [
        ({"status": "queued"}, "in_progress"),
        ({"status": "mystery"}, "unknown_status"),
        (httpx.ReadTimeout("slow"), "poll_error"),
    ],
)
async def test_overdue_job_is_resubmitted_once_then_failed(scope, fetch_result, reason):
    hid = await _add(scope, minutes_ago=600, tid="old", flags=_job(181))
    FakeAAI.jobs["old"] = fetch_result

    outcomes = await worker.transcription_leg()
    # Released, then re-submitted into the freed slot in the same cycle.
    assert outcomes == ["resubmit", "submitted"]
    row = await _get(scope, hid)
    assert row.ingest_status == "downloaded"
    assert row.assemblyai_transcript_id == "job-1"
    assert row.post_processing_flags["assemblyai_job"]["timeouts"] == 1

    # The re-submitted job also stalls past the timeout: now it fails.
    FakeAAI.jobs["job-1"] = fetch_result
    async with scope() as db:
        h = (await db.execute(select(Hearing).where(Hearing.id == hid))).scalar_one()
        h.post_processing_flags = {
            "assemblyai_job": {**_job(181)["assemblyai_job"], "timeouts": 1}
        }
    outcomes = await worker.transcription_leg()
    assert outcomes == ["timed_out"]
    row = await _get(scope, hid)
    assert row.ingest_status == "failed"
    assert row.ingest_error.startswith(f"assemblyai_timeout: job job-1 {reason}")
    # Counter reset so a manual /internal/retry-failed gets a fresh re-submit.
    assert row.post_processing_flags["assemblyai_job"]["timeouts"] == 0


async def test_job_within_timeout_is_left_alone(scope):
    hid = await _add(scope, minutes_ago=600, tid="young", flags=_job(179))
    await worker.transcription_leg()
    assert (await _get(scope, hid)).assemblyai_transcript_id == "young"


async def test_legacy_job_without_submit_time_starts_clock_now(scope):
    # Jobs submitted by the pre-hardening worker have no recorded submit time.
    # They must not be timed out on the first poll after deploy.
    hid = await _add(scope, minutes_ago=6000, tid="legacy")
    outcomes = await worker.transcription_leg()
    assert outcomes[0] == "in_progress"
    row = await _get(scope, hid)
    assert row.assemblyai_transcript_id == "legacy"
    assert "submitted_at" in row.post_processing_flags["assemblyai_job"]


async def test_unknown_job_404_is_released_immediately(scope):
    hid = await _add(scope, minutes_ago=600, tid="gone", flags=_job(5))
    req = httpx.Request("GET", "https://api.assemblyai.com/v2/transcript/gone")
    FakeAAI.jobs["gone"] = httpx.HTTPStatusError(
        "404", request=req, response=httpx.Response(404, request=req)
    )
    outcomes = await worker.transcription_leg()
    assert outcomes[0] == "resubmit"
    assert (await _get(scope, hid)).ingest_status == "downloaded"


async def test_completed_job_still_transcribes(scope):
    hid = await _add(scope, minutes_ago=600, tid="done", flags=_job(5))
    FakeAAI.jobs["done"] = {
        "status": "completed",
        "audio_duration": 12.5,
        "utterances": [{"text": "Hello", "start": 0, "end": 900, "speaker": "A"}],
    }
    assert await worker.transcription_leg() == ["transcribed"]
    row = await _get(scope, hid)
    assert (row.ingest_status, row.duration_ms) == ("transcribing", 12_500)
    async with scope() as db:
        segs = (
            await db.execute(select(TranscriptSegment).where(TranscriptSegment.hearing_id == hid))
        ).scalars().all()
    assert [s.text for s in segs] == ["Hello"]


async def test_audio_level_job_error_still_fails_the_hearing(scope):
    hid = await _add(scope, minutes_ago=600, tid="bad", flags=_job(5))
    FakeAAI.jobs["bad"] = {"status": "error", "error": "Transcoding failed"}
    await worker.transcription_leg()
    row = await _get(scope, hid)
    assert row.ingest_status == "failed"
    assert row.ingest_error == "assemblyai: Transcoding failed"


async def test_non_account_submit_error_still_fails_the_hearing(scope):
    hid = await _add(scope, minutes_ago=5)
    FakeAAI.submit_error = AssemblyAIError("submit HTTP 400; fields=audio_url")
    assert await worker.transcription_leg() == ["submit_failed"]
    row = await _get(scope, hid)
    assert row.ingest_status == "failed"
    assert worker.assemblyai_blocked() is False


# ---------------------------------------------------------------------------
# Billing / auth / quota: transient, cool-off, one log line, no secrets
# ---------------------------------------------------------------------------


def _block_lines(caplog):
    return [r for r in caplog.records if r.levelno >= logging.ERROR and "BLOCKED" in r.getMessage()]


async def test_billing_refusal_keeps_hearings_and_logs_once(scope, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="media.worker")
    ids = [await _add(scope, minutes_ago=m) for m in (30, 20, 10)]
    FakeAAI.submit_error = AssemblyAIBlockedError(
        "submit HTTP 400; reason=account_balance_negative", cause=BILLING_BLOCKED
    )

    assert await worker.transcription_leg() == ["blocked"]  # stops after the first refusal
    for hid in ids:
        row = await _get(scope, hid)
        assert (row.ingest_status, row.ingest_error, row.assemblyai_transcript_id) == (
            "downloaded", None, None,
        )
    lines = _block_lines(caplog)
    assert len(lines) == 1
    msg = lines[0].getMessage()
    assert msg.startswith("ASSEMBLYAI_BILLING_BLOCKED")
    assert SECRET_KEY not in msg

    # Inside the cool-off: no submit attempts, no new error line.
    FakeAAI.key_seen.clear()
    assert await worker.transcription_leg() == []
    assert FakeAAI.key_seen == []
    assert len(_block_lines(caplog)) == 1

    # Cool-off over and billing fixed: submissions resume, oldest first.
    monkeypatch.setattr(worker, "_aai_blocked_until_monotonic", 0.0)
    FakeAAI.submit_error = None
    assert await worker.transcription_leg() == ["submitted"] * 3


async def test_repeat_refusal_after_cooloff_logs_a_new_window(scope, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="media.worker")
    await _add(scope, minutes_ago=10)
    FakeAAI.submit_error = AssemblyAIBlockedError("x", cause=BILLING_BLOCKED)
    await worker.transcription_leg()
    monkeypatch.setattr(worker, "_aai_blocked_until_monotonic", 0.0)
    await worker.transcription_leg()
    assert len(_block_lines(caplog)) == 2


async def test_missing_api_key_is_an_auth_block_not_a_failure(scope, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="media.worker")
    monkeypatch.setattr(worker, "get_settings", lambda: _settings(assemblyai_api_key=""))
    hid = await _add(scope, minutes_ago=10)
    assert await worker.transcription_leg() == ["blocked"]
    assert (await _get(scope, hid)).ingest_status == "downloaded"
    assert _block_lines(caplog)[0].getMessage().startswith("ASSEMBLYAI_AUTH_BLOCKED")


async def test_billing_error_on_finished_job_requeues_hearing(scope):
    hid = await _add(scope, minutes_ago=600, tid="broke", flags=_job(5))
    FakeAAI.jobs["broke"] = {"status": "error", "error": "Your account balance is negative"}
    assert await worker.transcription_leg() == ["blocked"]
    row = await _get(scope, hid)
    assert (row.ingest_status, row.assemblyai_transcript_id) == ("downloaded", None)
    assert worker.assemblyai_blocked() is True


async def test_polling_continues_during_cooloff(scope, monkeypatch):
    # A block stops NEW submissions only; finished jobs must still land.
    monkeypatch.setattr(worker, "_aai_blocked_until_monotonic", 1e18)
    hid = await _add(scope, minutes_ago=600, tid="done", flags=_job(5))
    await _add(scope, minutes_ago=5)
    FakeAAI.jobs["done"] = {
        "status": "completed",
        "utterances": [{"text": "Hi", "start": 0, "end": 500, "speaker": "A"}],
    }
    assert await worker.transcription_leg() == ["transcribed"]
    assert (await _get(scope, hid)).ingest_status == "transcribing"
    assert FakeAAI.submitted == []


# ---------------------------------------------------------------------------
# Live record: hearings the live service heard wait for live_handoff
# ---------------------------------------------------------------------------

PENDING = {"live": {"status": "pending"}}


async def test_a_live_pending_hearing_waits_for_its_live_record(scope, monkeypatch):
    monkeypatch.setattr(worker, "get_settings", lambda: _settings(live_handoff_wait_minutes=360))
    pending = await _add(scope, minutes_ago=60, flags=PENDING)
    waited_out = await _add(scope, minutes_ago=400, flags=PENDING)
    rejected = await _add(scope, minutes_ago=50, flags={"live": {"status": "rejected"}})
    plain = await _add(scope, minutes_ago=40)

    await worker.transcription_leg()

    assert (await _get(scope, pending)).assemblyai_transcript_id is None
    for hid in (waited_out, rejected, plain):
        assert (await _get(scope, hid)).assemblyai_transcript_id is not None


async def test_the_live_handoff_takes_only_pending_hearings_inside_the_window(scope, monkeypatch):
    from legtrack_media import live_handoff

    monkeypatch.setattr(live_handoff, "get_settings", lambda: _settings(live_handoff_wait_minutes=360))
    pending = await _add(scope, minutes_ago=60, flags=PENDING)
    await _add(scope, minutes_ago=400, flags=PENDING)
    await _add(scope, minutes_ago=50, flags={"live": {"status": "rejected"}})
    await _add(scope, minutes_ago=30, tid="job-1", flags=PENDING)
    await _add(scope, minutes_ago=20)

    async with scope() as db:
        got = [h.id for h in (await db.execute(live_handoff.live_queue())).scalars()]
    assert got == [pending]
