"""Witness-capture pass tests.

The SLIQ fetch is monkeypatched and the DB session is a recording fake, so these
run without network or Postgres. They assert the idempotent DELETE-then-INSERT
shape + the parsed row payload — the SQL execution itself is covered by the
(DB-dependent) integration tests, which may not run in every environment.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import legtrack_media.witnesses as witnesses_mod
from legtrack_media.witnesses import capture_witnesses


class _RecordingSession:
    """Minimal async-session stand-in that records executed statements."""

    def __init__(self) -> None:
        self.deletes: list[object] = []
        self.inserts: list[tuple[object, object]] = []

    async def execute(self, statement, params=None):
        # The witness pass issues a DELETE (one arg) then an INSERT (statement +
        # rows). We classify by whether a params payload came along.
        if params is not None:
            self.inserts.append((statement, params))
        else:
            self.deletes.append(statement)
        return SimpleNamespace()


_FIXTURE = [
    {"textTags": {}},
    [
        {"parentKey": "-1", "text": "A. Item", "startTime": "2026-06-03T09:00:00"},
        {"parentKey": "k1", "text": "- Tiffany Wright, Director, DCFS", "startTime": "2026-06-03T09:05:30"},
        {"parentKey": "k1", "text": "- John Q Public", "startTime": None},
    ],
]


@pytest.mark.asyncio
async def test_capture_writes_parsed_rows(monkeypatch) -> None:
    async def fake_fetch(content_id, **kwargs):
        assert content_id == "31418"
        return _FIXTURE

    monkeypatch.setattr(witnesses_mod, "fetch_get_new_data", fake_fetch)

    import uuid

    hearing = SimpleNamespace(id=uuid.uuid4(), sliq_content_id="31418")
    db = _RecordingSession()
    count = await capture_witnesses(hearing, db)

    assert count == 2
    # Always a DELETE first (idempotency), then exactly one INSERT with 2 rows.
    assert len(db.deletes) == 1
    assert len(db.inserts) == 1
    _, rows = db.inserts[0]
    assert [r["name"] for r in rows] == ["Tiffany Wright", "John Q Public"]
    assert rows[0]["title"] == "Director"
    assert rows[0]["org"] == "DCFS"
    assert rows[0]["start_seconds"] == 330
    assert rows[1]["start_seconds"] is None
    assert all(r["hearing_id"] == hearing.id for r in rows)


@pytest.mark.asyncio
async def test_capture_no_content_id_is_noop() -> None:
    import uuid

    hearing = SimpleNamespace(id=uuid.uuid4(), sliq_content_id=None)
    db = _RecordingSession()
    count = await capture_witnesses(hearing, db)
    assert count == 0
    assert db.deletes == []
    assert db.inserts == []


@pytest.mark.asyncio
async def test_capture_sliq_failure_is_non_fatal(monkeypatch) -> None:
    import httpx

    async def boom(content_id, **kwargs):
        raise httpx.ConnectError("sliq down")

    monkeypatch.setattr(witnesses_mod, "fetch_get_new_data", boom)

    import uuid

    hearing = SimpleNamespace(id=uuid.uuid4(), sliq_content_id="31418")
    db = _RecordingSession()
    count = await capture_witnesses(hearing, db)
    # Non-fatal: returns 0, leaves rows untouched (no DELETE/INSERT issued).
    assert count == 0
    assert db.deletes == []
    assert db.inserts == []
