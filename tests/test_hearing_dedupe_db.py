"""DB-integration tests for duplicate-hearing supersede (migration 0021).

Covers the three layers end to end against a real Postgres:

  * Read filter — a superseded row vanishes from /hearings, /moments and
    /transcripts/search, while its children stay attached (supersede ≠ delete).
  * Deep-link self-heal — GET transcript/moments/chapters/witnesses on a
    superseded id answers 200 with the CANONICAL row's data.
  * Ingest guard — /internal/hearings/ready with a NEW slug that matches an
    existing hearing on (jurisdiction, date, norm title) + equal duration
    inserts the row born-superseded; missing duration, differing duration or
    an ambiguous match insert exactly as before (fail-safe).
  * Backfill — scripts/dedupe_hearings.py dry-run writes nothing; --apply
    supersedes the losers, keeps the richest row, skips differing-duration
    groups, and is idempotent.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_hearing_dedupe_db.py
"""

from __future__ import annotations

import os
import uuid
from datetime import date

import pytest
from sqlalchemy import select

import legtrack_media.api.internal as internal_mod

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

PUBLIC = "/api/modules/media"
READY = "/internal/hearings/ready"

D = date(2026, 5, 4)
TITLE_A = "REVENUE & TAXATION - HOUSE"
TITLE_A_VARIANT = "REVENUE  TAXATION - HOUSE"  # &-dropped VPS rendering
DUR = 2_491_000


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

    # Repoint sessionmaker() (used by the backfill script) at the test DB.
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
async def client(factory, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.auth import require_internal_token
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    # Platform-api stays out of these tests — link resolution is a no-op.
    async def _no_link(*args, **kwargs):
        return None, None

    async def _no_slug(*args, **kwargs):
        return None

    monkeypatch.setattr(internal_mod, "resolve_platform_link", _no_link)
    monkeypatch.setattr(internal_mod, "resolve_scheduled_meeting_by_slug", _no_slug)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_internal_token] = lambda: None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


async def _seed(
    factory,
    *,
    title=TITLE_A,
    hearing_date=D,
    duration_ms=DUR,
    segments=1,
    moments=0,
    slug_suffix="",
    superseded_by=None,
    sliq_content_id=None,
    jurisdiction="AR",
):
    from legtrack_media.models import Hearing, HearingMoment, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"seed-{uuid.uuid4()}{slug_suffix}",
            ingest_status="matched",
            jurisdiction=jurisdiction,
            title=title,
            date=hearing_date,
            video_url="https://cdn.example/h.mp4",
            duration_ms=duration_ms,
            superseded_by_hearing_id=superseded_by,
            sliq_content_id=sliq_content_id,
        )
        s.add(h)
        await s.flush()
        for i in range(segments):
            s.add(
                TranscriptSegment(
                    hearing_id=h.id,
                    idx=i,
                    diarization_label="A",
                    start_ms=i * 10_000,
                    end_ms=i * 10_000 + 8_000,
                    text=f"unique-needle segment {i}",
                    source_method="unknown",
                )
            )
        for i in range(moments):
            s.add(
                HearingMoment(
                    hearing_id=h.id,
                    idx=i,
                    start_ms=i * 60_000,
                    end_ms=i * 60_000 + 30_000,
                    seg_start_idx=0,
                    seg_end_idx=0,
                    title="Discussion of appeal timelines",
                    kind="bill_discussion",
                    quote="unique-needle segment 0",
                    score=0.5,
                    source_method="unknown",
                    model="test",
                )
            )
        await s.commit()
        return h.id


async def _hearing(factory, hid):
    from legtrack_media.models import Hearing

    async with factory() as s:
        return (
            await s.execute(select(Hearing).where(Hearing.id == hid))
        ).scalar_one()


def _ready_payload(**over):
    body = {
        "arkleg_hearing_id": f"2026-05-04-revenue--taxation--house-{uuid.uuid4()}",
        "title": TITLE_A_VARIANT,
        "date": D.isoformat(),
        "video_url": "https://cdn.example/v.mp4",
        "audio_url": "https://cdn.example/a.mp3",
        "duration_ms": DUR,
    }
    body.update(over)
    return body


# ---------------------------------------------------------------------------
# Read filter + deep-link self-heal
# ---------------------------------------------------------------------------


async def test_superseded_hidden_from_every_list_surface(client, factory):
    canonical = await _seed(factory, segments=3, moments=2)
    shadow = await _seed(factory, segments=1, moments=1, superseded_by=canonical)

    lst = (await client.get(f"{PUBLIC}/hearings?limit=200")).json()
    ids = [h["hearing_id"] for h in lst["hearings"]]
    assert str(canonical) in ids and str(shadow) not in ids
    assert lst["total"] == 1

    feed = (await client.get(f"{PUBLIC}/moments")).json()
    assert {m["hearing_id"] for m in feed["moments"]} == {str(canonical)}
    assert feed["total"] == 2

    hits = (await client.get(f"{PUBLIC}/transcripts/search?q=unique-needle")).json()
    assert {h["hearing_id"] for h in hits["hits"]} == {str(canonical)}


async def test_superseded_get_resolves_to_canonical(client, factory):
    canonical = await _seed(factory, segments=3, moments=2)
    shadow = await _seed(factory, segments=1, moments=1, superseded_by=canonical)

    for path, count_of in (
        ("transcript", ("segment_count", 3)),
        ("moments", ("moments", 2)),
    ):
        r = await client.get(f"{PUBLIC}/hearings/{shadow}/{path}")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["hearing_id"] == str(canonical)
        key, expected = count_of
        got = body[key]
        assert (len(got) if isinstance(got, list) else got) == expected

    for path in ("chapters", "witnesses"):
        r = await client.get(f"{PUBLIC}/hearings/{shadow}/{path}")
        assert r.status_code == 200
        assert r.json()["hearing_id"] == str(canonical)

    # Unknown ids still 404.
    r = await client.get(f"{PUBLIC}/hearings/{uuid.uuid4()}/transcript")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# Ingest guard
# ---------------------------------------------------------------------------


async def test_ready_with_matching_duplicate_inserts_born_superseded(client, factory):
    canonical = await _seed(factory)

    r = await client.post(READY, json=_ready_payload())
    assert r.status_code == 200, r.text
    assert r.json()["created"] is True

    row = await _hearing(factory, uuid.UUID(r.json()["id"]))
    assert row.superseded_by_hearing_id == canonical

    # The VPS existence check still answers 200 — no re-download loop.
    chk = await client.get(
        f"/internal/hearings/by-arkleg-id/{row.arkleg_hearing_id}"
    )
    assert chk.status_code == 200

    # And the shadow row never surfaces publicly.
    lst = (await client.get(f"{PUBLIC}/hearings?limit=200")).json()
    assert [h["hearing_id"] for h in lst["hearings"]] == [str(canonical)]


async def test_ready_fail_safe_paths_insert_visible(client, factory):
    await _seed(factory)

    # Different duration — could be a second real session; stays visible.
    r1 = await client.post(READY, json=_ready_payload(duration_ms=DUR + 60_000))
    assert (await _hearing(factory, uuid.UUID(r1.json()["id"]))).superseded_by_hearing_id is None

    # Missing duration — cannot prove same recording; stays visible.
    p = _ready_payload()
    del p["duration_ms"]
    r2 = await client.post(READY, json=p)
    assert (await _hearing(factory, uuid.UUID(r2.json()["id"]))).superseded_by_hearing_id is None

    # Different title — different hearing entirely.
    r3 = await client.post(
        READY, json=_ready_payload(title="JOINT BUDGET COMMITTEE")
    )
    assert (await _hearing(factory, uuid.UUID(r3.json()["id"]))).superseded_by_hearing_id is None


async def test_ready_ambiguous_match_inserts_visible(client, factory):
    # Two visible candidates already share date/title/duration (the pre-backfill
    # world): the guard must not guess between them.
    await _seed(factory)
    await _seed(factory)

    r = await client.post(READY, json=_ready_payload())
    row = await _hearing(factory, uuid.UUID(r.json()["id"]))
    assert row.superseded_by_hearing_id is None


async def test_ready_reingest_of_superseded_row_keeps_marker(client, factory):
    canonical = await _seed(factory)
    r = await client.post(READY, json=_ready_payload())
    shadow_slug = (await _hearing(factory, uuid.UUID(r.json()["id"]))).arkleg_hearing_id

    r2 = await client.post(READY, json=_ready_payload(arkleg_hearing_id=shadow_slug))
    assert r2.json()["created"] is False
    row = await _hearing(factory, uuid.UUID(r2.json()["id"]))
    assert row.superseded_by_hearing_id == canonical


# ---------------------------------------------------------------------------
# Ingest guard: shared SLIQ content id (audit 2026-10-18)
# ---------------------------------------------------------------------------

SLIQ = "31418"


async def test_ready_distinct_sliq_ids_stay_visible_despite_matching_metadata(client, factory):
    canonical = await _seed(factory, sliq_content_id=SLIQ)

    # Two recordings can share a committee, date and duration. An explicit
    # different content id must veto the weaker metadata duplicate match.
    r = await client.post(READY, json=_ready_payload(sliq_content_id="31419"))
    assert r.status_code == 200, r.text
    assert r.json()["created"] is True
    row = await _hearing(factory, uuid.UUID(r.json()["id"]))
    assert row.superseded_by_hearing_id is None
    assert row.sliq_content_id == "31419"
    assert (await _hearing(factory, canonical)).sliq_content_id == SLIQ

    lst = (await client.get(f"{PUBLIC}/hearings?limit=200")).json()
    assert {h["hearing_id"] for h in lst["hearings"]} == {str(canonical), str(row.id)}
    assert lst["total"] == 2


@pytest.mark.parametrize(
    ("existing_sliq_id", "incoming_sliq_id"),
    [(SLIQ, SLIQ), (SLIQ, None), (None, SLIQ), (None, None)],
    ids=["same-id", "incoming-legacy", "existing-legacy", "both-legacy"],
)
async def test_ready_compatible_sliq_ids_preserve_duplicate_matching(
    client, factory, existing_sliq_id, incoming_sliq_id
):
    canonical = await _seed(factory, sliq_content_id=existing_sliq_id)

    r = await client.post(READY, json=_ready_payload(sliq_content_id=incoming_sliq_id))
    assert r.status_code == 200, r.text
    row = await _hearing(factory, uuid.UUID(r.json()["id"]))
    assert row.superseded_by_hearing_id == canonical

    lst = (await client.get(f"{PUBLIC}/hearings?limit=200")).json()
    assert [h["hearing_id"] for h in lst["hearings"]] == [str(canonical)]


@pytest.mark.parametrize("sliq_content_id", [SLIQ, None], ids=["known-id", "legacy-null"])
async def test_hearing_state_returns_persisted_sliq_id_on_ready_and_lookup(
    client, factory, sliq_content_id
):
    payload = _ready_payload(sliq_content_id=sliq_content_id)
    ready = await client.post(READY, json=payload)
    assert ready.status_code == 200, ready.text
    assert ready.json()["sliq_content_id"] == sliq_content_id

    lookup = await client.get(f"/internal/hearings/by-arkleg-id/{payload['arkleg_hearing_id']}")
    assert lookup.status_code == 200, lookup.text
    assert lookup.json()["sliq_content_id"] == sliq_content_id

    # A retry omitting the id does not erase the stored identity. Report the
    # persisted value so downloader collision checks receive the same answer.
    del payload["sliq_content_id"]
    retried = await client.post(READY, json=payload)
    assert retried.status_code == 200, retried.text
    assert retried.json()["created"] is False
    assert retried.json()["sliq_content_id"] == sliq_content_id


async def test_ready_shared_sliq_id_supersedes_without_duration(client, factory):
    # The real VPS payload: no duration, a differently-rendered title, but the
    # same SLIQ content id. The duration guard cannot fire; the SLIQ one must.
    canonical = await _seed(factory, title="ARKANSAS LEGISLATIVE COUNCIL", sliq_content_id=SLIQ)
    p = _ready_payload(sliq_content_id=SLIQ)
    del p["duration_ms"]

    r = await client.post(READY, json=p)
    assert r.status_code == 200, r.text
    row = await _hearing(factory, uuid.UUID(r.json()["id"]))
    assert row.superseded_by_hearing_id == canonical

    # VPS existence check answers 200 for the new slug (no re-download loop),
    # and only the canonical row is visible.
    chk = await client.get(f"/internal/hearings/by-arkleg-id/{row.arkleg_hearing_id}")
    assert chk.status_code == 200
    lst = (await client.get(f"{PUBLIC}/hearings?limit=200")).json()
    assert [h["hearing_id"] for h in lst["hearings"]] == [str(canonical)]

    # Canonical row's own fields are not touched by the duplicate's ingest.
    canon = await _hearing(factory, canonical)
    assert canon.video_url == "https://cdn.example/h.mp4"
    assert canon.title == "ARKANSAS LEGISLATIVE COUNCIL"


async def test_ready_sliq_legacy_pair_left_untouched_new_row_points_at_oldest(
    client, factory
):
    # Prod already holds visible pairs sharing a SLIQ id (0a54f199/679bc86e,
    # 57df40e3/8e59e970). A third ingest must not add a visible row, and the
    # existing pair must not be modified.
    oldest = await _seed(factory, sliq_content_id=SLIQ)
    newer = await _seed(factory, sliq_content_id=SLIQ)

    r = await client.post(READY, json=_ready_payload(sliq_content_id=SLIQ, duration_ms=None))
    row = await _hearing(factory, uuid.UUID(r.json()["id"]))
    assert row.superseded_by_hearing_id == oldest
    assert (await _hearing(factory, oldest)).superseded_by_hearing_id is None
    assert (await _hearing(factory, newer)).superseded_by_hearing_id is None


async def test_ready_sliq_guard_fail_safe_paths(client, factory):
    await _seed(factory, title="SOMETHING ELSE", sliq_content_id=SLIQ)

    # Different SLIQ id, nothing else matching: a new visible hearing.
    r1 = await client.post(
        READY, json=_ready_payload(sliq_content_id="99999", duration_ms=None)
    )
    assert (await _hearing(factory, uuid.UUID(r1.json()["id"]))).superseded_by_hearing_id is None

    # Same SLIQ id but a conflicting date: not trusted as the same recording.
    r2 = await client.post(
        READY,
        json=_ready_payload(sliq_content_id=SLIQ, duration_ms=None, date="2026-05-05"),
    )
    assert (await _hearing(factory, uuid.UUID(r2.json()["id"]))).superseded_by_hearing_id is None

    # Same SLIQ id in another jurisdiction: ids are per-state, no match.
    r3 = await client.post(
        READY,
        json=_ready_payload(sliq_content_id=SLIQ, duration_ms=None, jurisdiction="MS"),
    )
    assert (await _hearing(factory, uuid.UUID(r3.json()["id"]))).superseded_by_hearing_id is None


async def test_ready_reingest_same_slug_with_sliq_is_plain_upsert(client, factory):
    # Re-posting the canonical's OWN slug must stay the normal idempotent
    # upsert, never supersede the row onto itself.
    r1 = await client.post(READY, json=_ready_payload(sliq_content_id=SLIQ))
    slug = (await _hearing(factory, uuid.UUID(r1.json()["id"]))).arkleg_hearing_id
    r2 = await client.post(READY, json=_ready_payload(arkleg_hearing_id=slug, sliq_content_id=SLIQ))
    assert r2.json()["created"] is False
    assert r2.json()["id"] == r1.json()["id"]
    assert (await _hearing(factory, uuid.UUID(r2.json()["id"]))).superseded_by_hearing_id is None


# ---------------------------------------------------------------------------
# Backfill script
# ---------------------------------------------------------------------------


async def test_backfill_supersedes_losers_and_is_idempotent(client, factory):
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "dedupe_hearings",
        pathlib.Path(__file__).parent.parent / "scripts" / "dedupe_hearings.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    rich = await _seed(factory, segments=5, moments=3)
    poor = await _seed(factory, segments=2, moments=1, slug_suffix="-truncat")
    # Same title/date but DIFFERENT durations — must be skipped, both visible.
    s1 = await _seed(factory, title="STATE AGENCIES", duration_ms=100_000)
    s2 = await _seed(factory, title="STATE AGENCIES", duration_ms=200_000)

    dry = await script.sweep(apply=False)
    assert dry == {"groups": 1, "superseded": 1, "skipped_duration": 1}
    assert (await _hearing(factory, poor)).superseded_by_hearing_id is None

    applied = await script.sweep(apply=True)
    assert applied == {"groups": 1, "superseded": 1, "skipped_duration": 1}
    assert (await _hearing(factory, poor)).superseded_by_hearing_id == rich
    assert (await _hearing(factory, rich)).superseded_by_hearing_id is None
    assert (await _hearing(factory, s1)).superseded_by_hearing_id is None
    assert (await _hearing(factory, s2)).superseded_by_hearing_id is None

    # Idempotent: the shadow row is out of grouping, nothing new happens.
    again = await script.sweep(apply=True)
    assert again["superseded"] == 0

    # Visible list dropped 56→28-style: only 3 canonical rows remain.
    lst = (await client.get(f"{PUBLIC}/hearings?limit=200")).json()
    assert lst["total"] == 3


async def test_ready_flags_a_new_hearing_the_live_service_heard(client, factory, monkeypatch):
    from legtrack_media.models import Hearing

    asked = []

    async def _flag(content_id):
        asked.append(content_id)
        return {"status": "pending", "final_segments": 40} if content_id == "90001" else None

    monkeypatch.setattr(internal_mod, "pending_flag", _flag)
    heard = _ready_payload(sliq_content_id="90001", title="HOUSE EDUCATION", duration_ms=None)
    unheard = _ready_payload(sliq_content_id="90002", title="SENATE AGRICULTURE", duration_ms=None)
    for p in (heard, unheard, heard):
        assert (await client.post(READY, json=p)).status_code == 200

    assert asked == ["90001", "90002"]  # a re-ingest is not asked again
    async with factory() as s:
        rows = {h.sliq_content_id: h for h in (await s.execute(select(Hearing))).scalars()}
    assert rows["90001"].post_processing_flags == {"live": {"status": "pending", "final_segments": 40}}
    assert rows["90002"].post_processing_flags == {}
    assert rows["90001"].ingest_status == "downloaded"
