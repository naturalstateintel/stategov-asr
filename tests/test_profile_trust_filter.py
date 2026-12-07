"""The matcher must not load untrustworthy voiceprints.

A profile can be internally consistent and still be a different person, because
enrollment clips were cut from diarization clusters a human named. Three of the 27
checkable profiles turned out that way, and one of them (Dwight Tosh) matched a
real cluster at 0.910 — above the 0.82 auto-attribute bar — and wrote a wrong name.
Similarity cannot catch it, so the matcher has to refuse the profile itself.

These tests EXECUTE load_voice_profiles against a stub session rather than only
importing it. An earlier version of this guard referenced a module-level
``settings`` that does not exist in that scope, which imports fine and raises
NameError the first time a hearing is processed. Import checks cannot see that.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

from legtrack_media.config import get_settings
from legtrack_media.worker import load_voice_profiles


class _Result:
    def __init__(self, rows, scalar=None):
        self._rows = rows
        self._scalar = scalar

    def all(self):
        return self._rows

    def scalar(self):
        return self._scalar


class _StubSession:
    """Records the compiled WHERE clause so the filter can be asserted on."""

    def __init__(self, rows):
        self.rows = rows
        self.statements = []

    async def execute(self, stmt):
        self.statements.append(str(stmt))
        # first call in load_voice_profiles is the COUNT
        if "count" in str(stmt).lower():
            return _Result([], scalar=len(self.rows))
        return _Result(self.rows)


def _run(rows):
    db = _StubSession(rows)
    out = asyncio.run(load_voice_profiles(db))
    return out, db


def test_load_profiles_executes_and_returns_pairs():
    pid = uuid.uuid4()
    out, _ = _run([(pid, [0.1, 0.2, 0.3])])
    assert out == [(pid, [0.1, 0.2, 0.3])]


def test_quarantined_profiles_are_filtered_in_sql():
    _, db = _run([(uuid.uuid4(), [0.1, 0.2])])
    select_stmt = [s for s in db.statements if "count" not in s.lower()][0]
    assert "quarantined_at IS NULL" in select_stmt


def test_verified_requirement_is_applied_when_enabled():
    settings = get_settings()
    assert settings.voice_require_verified_profiles is True, "shipping default"
    _, db = _run([(uuid.uuid4(), [0.1, 0.2])])
    select_stmt = [s for s in db.statements if "count" not in s.lower()][0]
    assert "identity_verified_at IS NOT NULL" in select_stmt


def test_no_crash_when_every_profile_is_filtered_out():
    # The expected state immediately after this change ships and before
    # verify_profiles.py has run: nothing is verified, so nothing matches. It must
    # degrade to "attribute nothing", never raise.
    out, _ = _run([])
    assert out == []
