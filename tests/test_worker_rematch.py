"""Worker trickle-loop wiring — `_rematch_pass` honors the kill switch and never
lets a re-match failure break the poll cycle. Pure (no DB)."""

from __future__ import annotations

import pytest

import legtrack_media.worker as worker


@pytest.fixture(autouse=True)
def reset_cadence(monkeypatch):
    monkeypatch.setattr(worker.get_settings(), "v1_write_names", True)
    monkeypatch.setattr(worker, "_last_rematch_monotonic", None, raising=False)
    monkeypatch.setattr(worker, "REMATCH_INTERVAL_SECONDS", 900, raising=False)


async def test_rematch_pass_runs_when_enabled(monkeypatch):
    calls = []

    async def fake_rematch_pending(**kwargs):
        calls.append(kwargs)
        return {"resolved": 2}

    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    monkeypatch.setattr(worker, "rematch_pending", fake_rematch_pending)

    await worker._rematch_pass()

    assert calls == [{"dry_run": False}]  # applies, not a dry run


async def test_rematch_pass_skipped_when_disabled(monkeypatch):
    calls = []

    async def fake_rematch_pending(**kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(worker, "REMATCH_ENABLED", False)
    monkeypatch.setattr(worker, "rematch_pending", fake_rematch_pending)

    await worker._rematch_pass()

    assert calls == []  # kill switch respected


async def test_rematch_pass_swallows_failures(monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    monkeypatch.setattr(worker, "rematch_pending", boom)

    # Must not raise — a re-match failure is non-fatal to the worker.
    await worker._rematch_pass()


async def test_rematch_skips_idle_polls_and_runs_at_interval(monkeypatch):
    calls = []
    now = [100.0]

    async def rematch(**kwargs):
        calls.append(kwargs)
        return {"resolved": 0}

    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    monkeypatch.setattr(worker, "rematch_pending", rematch)
    monkeypatch.setattr(worker.time, "monotonic", lambda: now[0])
    await worker._rematch_pass()  # startup sweeps immediately
    for elapsed in range(60, 900, 60):
        now[0] = 100.0 + elapsed
        await worker._rematch_pass()
    assert len(calls) == 1
    now[0] = 1000.0  # changed profiles / pending backlog picked up at next sweep
    await worker._rematch_pass()
    assert calls == [{"dry_run": False}, {"dry_run": False}]


async def test_rematch_failure_is_throttled_but_retried(monkeypatch):
    calls = []
    now = [0.0]

    async def rematch(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("db down")

    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    monkeypatch.setattr(worker, "rematch_pending", rematch)
    monkeypatch.setattr(worker.time, "monotonic", lambda: now[0])
    await worker._rematch_pass()
    now[0] = 60.0
    await worker._rematch_pass()
    assert len(calls) == 1
    now[0] = 900.0
    await worker._rematch_pass()
    assert len(calls) == 2


async def test_disabled_pass_does_not_delay_first_enabled_sweep(monkeypatch):
    calls = []

    async def rematch(**kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(worker, "rematch_pending", rematch)
    monkeypatch.setattr(worker, "REMATCH_ENABLED", False)
    await worker._rematch_pass()
    assert worker._last_rematch_monotonic is None
    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    await worker._rematch_pass()
    assert len(calls) == 1


async def test_zero_interval_restores_every_poll_behavior(monkeypatch):
    calls = []

    async def rematch(**kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    monkeypatch.setattr(worker, "REMATCH_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(worker, "rematch_pending", rematch)
    await worker._rematch_pass()
    await worker._rematch_pass()
    assert len(calls) == 2


async def test_v1_disabled_skips_even_at_startup(monkeypatch, caplog):
    monkeypatch.setattr(worker.get_settings(), "v1_write_names", False)
    monkeypatch.setattr(worker, "REMATCH_ENABLED", True)
    await worker._rematch_pass()
    assert worker._last_rematch_monotonic is None and not caplog.records


async def test_live_v2_queues_unknown_without_loading_or_matching_v1(monkeypatch, caplog):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock
    from uuid import uuid4

    settings = worker.get_settings()
    for key, value in dict(v1_write_names=False, speaker_v2_mode="live", evidence_pass_mode="off",
                           evidence_attribute_mode="off").items():
        monkeypatch.setattr(settings, key, value)
    db = AsyncMock()
    db.execute.return_value = MagicMock()
    db.execute.return_value.scalars.return_value = []

    @asynccontextmanager
    async def scope():
        yield db

    client = MagicMock()
    client.__aenter__.return_value.head = AsyncMock(return_value=SimpleNamespace(status_code=200, raise_for_status=lambda: None))
    monkeypatch.setattr(worker.httpx, "AsyncClient", lambda **kw: client)
    monkeypatch.setattr(worker, "session_scope", scope)
    monkeypatch.setattr(worker.stages, "record_safe", AsyncMock())
    monkeypatch.setattr(worker, "_start_moments_fast_path", MagicMock())
    for fn in ("_segment_repair_pass", "load_voice_profiles", "_speaker_v2_pass", "rebuild_turns_for_hearing"):
        monkeypatch.setattr(worker, fn, AsyncMock())
    monkeypatch.setattr(worker, "top_matches", MagicMock(side_effect=AssertionError))
    segment = SimpleNamespace(idx=1, source_method="unknown", evidence=None, diarization_label="A",
                              text="Thank you.", start_ms=0, end_ms=1000)
    monkeypatch.setattr(worker, "load_segments", AsyncMock(return_value=[segment]))
    hearing = SimpleNamespace(id=uuid4(), arkleg_hearing_id="test", jurisdiction="AR", audio_url="unused")
    assert await worker.process_one_hearing(hearing) == "ok"
    worker.load_voice_profiles.assert_not_awaited()
    worker._speaker_v2_pass.assert_awaited_once_with(hearing)
    assert "no trusted voice profiles" not in caplog.text
    queue, = [c.args[1] for c in db.execute.await_args_list if str(c.args[0]).startswith("INSERT INTO speaker_review_queue")]
    assert queue[0]["diarization_label"] == "A" and not queue[0]["candidates"]
