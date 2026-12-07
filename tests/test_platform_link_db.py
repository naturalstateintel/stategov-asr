"""DB-integration tests for the self-healing media↔platform hearing link.

Covers the two halves of the mechanism end to end against a real Postgres
(platform-api itself is stubbed at the HTTP-fetcher seam):

  * `/internal/hearings/ready` — a new AR hearing WITHOUT a slug links
    automatically from title+date; a re-ingest of a still-unlinked hearing
    re-resolves; an ambiguous match stays NULL; an existing link is never
    overwritten.
  * `relink_unlinked` — the worker sweep links the unlinked backlog, leaves
    ambiguous rows NULL, and ignores MS rows (owned by the platform-side
    `ms_media_meetings` sync).

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_platform_link_db.py
"""

from __future__ import annotations

import os
import uuid
from datetime import date

import pytest
from sqlalchemy import select

import legtrack_media.platform_link as pl

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

READY = "/internal/hearings/ready"

MEETING = uuid.uuid4()
OTHER = uuid.uuid4()
D = date(2026, 7, 1)
TITLE = "PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE AND HOUSE"
DESC = "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE"


@pytest.fixture
async def factory():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.db as db_mod
    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    fac = async_sessionmaker(eng, expire_on_commit=False)

    # Repoint session_scope() (used by relink_unlinked) at the test DB.
    prev_engine, prev_maker = db_mod._engine, db_mod._sessionmaker
    db_mod._engine, db_mod._sessionmaker = eng, fac
    try:
        yield fac
    finally:
        db_mod._engine, db_mod._sessionmaker = prev_engine, prev_maker
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()


@pytest.fixture
async def client(factory):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.auth import require_internal_token
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_internal_token] = lambda: None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


def _stub_platform(monkeypatch, *, canonical=None, by_slug=None, meetings=()):
    async def fake_canonical(title):
        return canonical

    async def fake_by_slug(slug):
        return by_slug

    async def fake_meetings(d):
        return list(meetings)

    monkeypatch.setattr(pl, "resolve_canonical_committee", fake_canonical)
    monkeypatch.setattr(pl, "resolve_scheduled_meeting_by_slug", fake_by_slug)
    monkeypatch.setattr(pl, "fetch_meetings_on_date", fake_meetings)


def _payload(**overrides):
    body = {
        "arkleg_hearing_id": "2026-07-01-public-health-welfare-and-labor",
        "title": TITLE,
        "date": D.isoformat(),
        "video_url": "https://cdn.example/v.mp4",
        "audio_url": "https://cdn.example/a.mp3",
    }
    body.update(overrides)
    return body


async def _get_hearing(factory, arkleg_hearing_id):
    from legtrack_media.models import Hearing

    async with factory() as s:
        return (
            await s.execute(
                select(Hearing).where(Hearing.arkleg_hearing_id == arkleg_hearing_id)
            )
        ).scalar_one()


async def test_new_ar_hearing_without_slug_links_automatically(
    client, factory, monkeypatch
):
    _stub_platform(
        monkeypatch, meetings=[(str(MEETING), "2026-07-01-public-health", DESC, None)]
    )
    r = await client.post(READY, json=_payload())
    assert r.status_code == 200 and r.json()["created"] is True

    row = await _get_hearing(factory, _payload()["arkleg_hearing_id"])
    assert row.platform_scheduled_meeting_id == MEETING
    assert row.arkleg_hearing_slug == "2026-07-01-public-health"


async def test_reingest_of_unlinked_hearing_re_resolves(client, factory, monkeypatch):
    # First ingest: platform has no meeting row yet (VPS-before-ingester race).
    _stub_platform(monkeypatch, meetings=[])
    r = await client.post(READY, json=_payload())
    assert r.status_code == 200
    row = await _get_hearing(factory, _payload()["arkleg_hearing_id"])
    assert row.platform_scheduled_meeting_id is None

    # Re-ingest after the meeting landed: the conflict path re-resolves.
    _stub_platform(monkeypatch, meetings=[(str(MEETING), "the-slug", DESC, None)])
    r = await client.post(READY, json=_payload())
    assert r.status_code == 200 and r.json()["created"] is False
    row = await _get_hearing(factory, _payload()["arkleg_hearing_id"])
    assert row.platform_scheduled_meeting_id == MEETING
    assert row.arkleg_hearing_slug == "the-slug"


async def test_ambiguous_match_stays_null(client, factory, monkeypatch):
    _stub_platform(
        monkeypatch,
        meetings=[(str(MEETING), None, DESC, None), (str(OTHER), None, DESC, None)],
    )
    r = await client.post(READY, json=_payload())
    assert r.status_code == 200
    row = await _get_hearing(factory, _payload()["arkleg_hearing_id"])
    assert row.platform_scheduled_meeting_id is None


async def test_existing_link_is_never_overwritten(client, factory, monkeypatch):
    _stub_platform(monkeypatch, meetings=[])
    r = await client.post(
        READY, json=_payload(platform_scheduled_meeting_id=str(MEETING))
    )
    assert r.status_code == 200

    # Re-ingest claiming a DIFFERENT meeting — COALESCE keeps the original.
    r = await client.post(
        READY, json=_payload(platform_scheduled_meeting_id=str(OTHER))
    )
    assert r.status_code == 200
    row = await _get_hearing(factory, _payload()["arkleg_hearing_id"])
    assert row.platform_scheduled_meeting_id == MEETING


async def test_relink_sweep_links_backlog_and_leaves_ambiguous_null(
    factory, monkeypatch
):
    from legtrack_media.models import Hearing

    linked_target = uuid.uuid4()
    async with factory() as s:
        s.add_all(
            [
                Hearing(arkleg_hearing_id="ar-matchable", title=TITLE, date=D),
                Hearing(
                    arkleg_hearing_id="ar-ambiguous",
                    title="JOINT BUDGET COMMITTEE",
                    date=D,
                ),
                Hearing(
                    arkleg_hearing_id="ms-row",
                    title=TITLE,
                    date=D,
                    jurisdiction="MS",
                ),
                Hearing(
                    arkleg_hearing_id="ar-already-linked",
                    title=TITLE,
                    date=D,
                    platform_scheduled_meeting_id=linked_target,
                ),
            ]
        )
        await s.commit()

    _stub_platform(
        monkeypatch,
        meetings=[
            (str(MEETING), "ph-slug", DESC, None),
            (str(OTHER), None, "JOINT BUDGET COMMITTEE", None),
            (str(uuid.uuid4()), None, "JOINT BUDGET COMMITTEE", None),
        ],
    )
    counters = await pl.relink_unlinked()
    assert counters == {
        "candidates": 2,
        "linked": 1,
        "slug_only": 0,
        "unresolved": 1,
    }

    async with factory() as s:
        rows = {
            h.arkleg_hearing_id: h
            for h in (await s.execute(select(Hearing))).scalars()
        }
    assert rows["ar-matchable"].platform_scheduled_meeting_id == MEETING
    assert rows["ar-matchable"].arkleg_hearing_slug == "ph-slug"
    assert rows["ar-ambiguous"].platform_scheduled_meeting_id is None
    assert rows["ms-row"].platform_scheduled_meeting_id is None
    assert rows["ar-already-linked"].platform_scheduled_meeting_id == linked_target


async def test_relink_sweep_persists_derived_slug_when_unlinked(factory, monkeypatch):
    from legtrack_media.models import Hearing

    async with factory() as s:
        s.add(Hearing(arkleg_hearing_id="ar-slug-only", title=TITLE, date=D))
        await s.commit()

    _stub_platform(
        monkeypatch, canonical="PUBLIC HEALTH- SENATE AND HOUSE", meetings=[]
    )
    counters = await pl.relink_unlinked()
    assert counters["slug_only"] == 1 and counters["linked"] == 0

    row = await _get_hearing(factory, "ar-slug-only")
    assert row.platform_scheduled_meeting_id is None
    assert row.arkleg_hearing_slug == "2026-07-01-public-health-senate-and-house"

    # Second pass: slug already persisted, nothing new — counted unresolved.
    counters = await pl.relink_unlinked()
    assert counters == {
        "candidates": 1,
        "linked": 0,
        "slug_only": 0,
        "unresolved": 1,
    }
