"""Worker wiring for the speaker-naming resume sweep: off switches, cadence,
try cap, and failures never break the poll cycle. Pure (no DB)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import legtrack_media.speakers.v2.resume as resume
import legtrack_media.worker as worker

WRITTEN = datetime(2026, 10, 26, tzinfo=UTC)


class FakeDb:
    def __init__(self):
        self.hearings = {}

    async def execute(self, stmt):
        hid = stmt.compile().params["id_1"]
        return SimpleNamespace(scalar_one=lambda: self.hearings[hid])


@pytest.fixture
def env(monkeypatch):
    db = FakeDb()
    state = {"settings": SimpleNamespace(speaker_v2_mode="live", speaker_v2_resume_since="2026-10-19"),
             "found": [], "tries": [], "ran": []}

    @asynccontextmanager
    async def scope():
        yield db

    async def find(_db, mode, since):
        assert mode == "live" and str(since) == "2026-10-19"
        return state["found"]

    async def record(_db, hid, written, tries):
        state["tries"].append((hid, tries))

    async def v2_pass(hearing):
        state["ran"].append(hearing.id)

    monkeypatch.setattr(worker, "_last_v2_resume_monotonic", None)
    monkeypatch.setattr(worker, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(worker, "session_scope", scope)
    monkeypatch.setattr(worker, "_speaker_v2_pass", v2_pass)
    monkeypatch.setattr(resume, "find_unfinished", find)
    monkeypatch.setattr(resume, "record_try", record)
    state["db"] = db
    return state


def _found(env, tries):
    hid = uuid.uuid4()
    env["db"].hearings[hid] = SimpleNamespace(id=hid)
    env["found"].append((hid, WRITTEN, tries))
    return hid


async def test_reruns_the_first_hearing_with_tries_left(env):
    _found(env, resume.MAX_TRIES)
    hid = _found(env, 1)
    _found(env, 0)
    await worker._speaker_v2_resume_pass()
    assert env["tries"] == [(hid, 2)]
    assert env["ran"] == [hid]


async def test_out_of_tries_runs_nothing(env):
    _found(env, resume.MAX_TRIES)
    await worker._speaker_v2_resume_pass()
    assert env["ran"] == [] and env["tries"] == []


@pytest.mark.parametrize("mode,since", [("off", "2026-10-19"), ("live", "")])
async def test_off_switches(env, mode, since):
    env["settings"] = SimpleNamespace(speaker_v2_mode=mode, speaker_v2_resume_since=since)
    _found(env, 0)
    await worker._speaker_v2_resume_pass()
    assert env["ran"] == []


async def test_runs_at_boot_then_waits_for_the_interval(env, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    _found(env, 0)
    await worker._speaker_v2_resume_pass()
    clock[0] += worker.SPEAKER_V2_RESUME_INTERVAL_SECONDS - 1
    await worker._speaker_v2_resume_pass()
    assert len(env["ran"]) == 1
    clock[0] += 1
    await worker._speaker_v2_resume_pass()
    assert len(env["ran"]) == 2


async def test_failure_is_swallowed(env, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(resume, "find_unfinished", boom)
    await worker._speaker_v2_resume_pass()  # must not raise
