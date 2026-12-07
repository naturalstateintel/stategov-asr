"""DB-integration tests for the clip-feed hearing_moments contract
(specs/clip-feed.md).

Moments are GENERATED ELSEWHERE — the app-side moment-ranking pass POSTs the
finished set into the admin write endpoint. This exercises the storage + API
contract end to end:

  * POST /admin/hearings/{id}/moments (admin-token-gated) replaces the set;
    idx is assigned server-side from start_ms order; an empty list clears.
  * GET  /hearings/{id}/moments round-trips the set (404 unknown hearing,
    empty list when none — hide-not-fake).
  * GET  /moments (bulk feed source) inlines hearing context, filters by
    bill / since (speaker filtering removed by story 1.3), and orders
    newest-hearing-first then score.
  * GET  /hearings flips has_moments.
  * Invalid spans / double speaker identity 422.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_moments_db.py
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import date

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

ADMIN = "/api/modules/media/admin"
PUBLIC = "/api/modules/media"


@pytest.fixture
async def engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


@pytest.fixture
async def client(engine):
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from legtrack_media.auth import require_admin
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[require_admin] = lambda: "test@admin"

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


async def _seed_hearing(factory, *, hearing_date: date | None = None, title="Test Committee"):
    from legtrack_media.models import Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            ingest_status="matched",
            jurisdiction="AR",
            title=title,
            date=hearing_date,
            video_url="https://cdn.example/h.mp4",
            duration_ms=3_600_000,
        )
        s.add(h)
        await s.flush()
        s.add(
            TranscriptSegment(
                hearing_id=h.id, idx=0, diarization_label="A",
                start_ms=0, end_ms=8_000, text="hello", source_method="unknown",
            )
        )
        await s.commit()
        return h.id


def _moment(start_ms=10_000, **over):
    m = {
        "start_ms": start_ms,
        "end_ms": start_ms + 45_000,
        "seg_start_idx": 0,
        "seg_end_idx": 0,
        "title": "Discussion of HB1004 appeal timelines",
        "kind": "bill_discussion",
        "bill": "HB1004",
        "quote": "hello",
        "score": 0.8,
        "source_method": "unknown",
    }
    m.update(over)
    return m


async def test_moments_replace_all_round_trip(client):
    c, factory = client
    hid = await _seed_hearing(factory)

    # Before: empty list (not 404); list shows has_moments=false.
    r0 = await c.get(f"{PUBLIC}/hearings/{hid}/moments")
    assert r0.status_code == 200, r0.text
    assert r0.json() == {"hearing_id": str(hid), "moments": []}
    lst0 = await c.get(f"{PUBLIC}/hearings")
    item0 = next(h for h in lst0.json()["hearings"] if h["hearing_id"] == str(hid))
    assert item0["has_moments"] is False

    # Write two moments OUT of start order — idx is assigned by start_ms.
    w = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={
            "model": "test-model",
            "moments": [
                _moment(120_000, title="Vote on HB1004", kind="disposition",
                        disposition="passed", score=1.0),
                _moment(10_000),
            ],
        },
    )
    assert w.status_code == 200, w.text
    assert w.json() == {"ok": True, "hearing_id": str(hid), "moments": 2}

    r1 = await c.get(f"{PUBLIC}/hearings/{hid}/moments")
    body = r1.json()
    assert [m["idx"] for m in body["moments"]] == [0, 1]
    assert body["moments"][0]["start_ms"] == 10_000
    assert body["moments"][1]["title"] == "Vote on HB1004"
    assert body["moments"][1]["disposition"] == "passed"
    assert body["moments"][1]["model"] == "test-model"
    assert body["moments"][1]["generated_at"] is not None
    # Speaker identity is not served on a moment at all (story 1.3) — a moment
    # is a clip of voice-attributed transcript, so there is no key to guess into.
    assert not {
        "legislator_id",
        "legislator_name",
        "external_speaker_id",
        "speaker_display_name",
        "speaker_confidence",
        "source_method",
    } & set(body["moments"][0])
    # `why` is server-side only — never exposed on the read.
    assert "why" not in body["moments"][0]
    # Fresh moments await the framing pass; clients letterbox until 'framed'.
    assert body["moments"][0]["framing_status"] == "pending"
    assert body["moments"][0]["crop_center_x"] is None
    # framing_detail is server-side diagnostics, never exposed.
    assert "framing_detail" not in body["moments"][0]

    lst1 = await c.get(f"{PUBLIC}/hearings")
    item1 = next(h for h in lst1.json()["hearings"] if h["hearing_id"] == str(hid))
    assert item1["has_moments"] is True

    # Re-run replaces (one moment now), empty list clears.
    w2 = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={"moments": [_moment(50_000, title="Testimony on HB1004", kind="testimony")]},
    )
    assert w2.json()["moments"] == 1
    r2 = await c.get(f"{PUBLIC}/hearings/{hid}/moments")
    assert len(r2.json()["moments"]) == 1
    assert r2.json()["moments"][0]["title"] == "Testimony on HB1004"

    w3 = await c.post(f"{ADMIN}/hearings/{hid}/moments", json={"moments": []})
    assert w3.json()["moments"] == 0
    r3 = await c.get(f"{PUBLIC}/hearings/{hid}/moments")
    assert r3.json()["moments"] == []


async def test_moments_bulk_feed_filters_and_order(client):
    c, factory = client
    older = await _seed_hearing(factory, hearing_date=date(2026, 7, 1), title="Older")
    newer = await _seed_hearing(factory, hearing_date=date(2026, 7, 5), title="Newer")
    leg = uuid.uuid4()

    await c.post(
        f"{ADMIN}/hearings/{older}/moments",
        json={"moments": [
            _moment(10_000, bill="HB1004", score=0.9),
            _moment(90_000, title="Rep. Example on SB2", bill="SB2",
                    kind="member_remarks", legislator_id=str(leg),
                    speaker_confidence=0.93, source_method="manual", score=0.5),
        ]},
    )
    await c.post(
        f"{ADMIN}/hearings/{newer}/moments",
        json={"moments": [_moment(20_000, title="Agency testimony on HB1004",
                                  kind="testimony", score=0.4)]},
    )

    # Unfiltered: newer hearing first despite lower score; then older by score.
    feed = (await c.get(f"{PUBLIC}/moments")).json()
    assert feed["total"] == 3
    assert [m["hearing_title"] for m in feed["moments"]] == ["Newer", "Older", "Older"]
    assert feed["moments"][1]["score"] == 0.9
    # Hearing context inlined for direct playback.
    assert feed["moments"][0]["video_url"] == "https://cdn.example/h.mp4"
    assert feed["moments"][0]["content_duration_ms"] == 3_600_000
    assert feed["moments"][0]["jurisdiction"] == "AR"

    # Filter by legislator is GONE (story 1.3), not narrowed: the param is
    # unknown, so it is ignored and the full feed comes back unfiltered. The
    # attributed moment is served with no trace of its speaker.
    by_leg = (await c.get(f"{PUBLIC}/moments", params={"legislator_id": str(leg)})).json()
    assert by_leg["total"] == 3
    assert str(leg) not in json.dumps(by_leg)
    assert all(
        not {
            "legislator_id",
            "legislator_name",
            "external_speaker_id",
            "speaker_display_name",
            "speaker_confidence",
            "source_method",
        } & set(m)
        for m in by_leg["moments"]
    )

    # Filter: by bill (case-insensitive exact token).
    by_bill = (await c.get(f"{PUBLIC}/moments", params={"bill": "hb1004"})).json()
    assert by_bill["total"] == 2

    # Filter: since date bounds to the newer hearing.
    since = (await c.get(f"{PUBLIC}/moments", params={"since": "2026-07-03"})).json()
    assert since["total"] == 1
    assert since["moments"][0]["hearing_title"] == "Newer"

    # Bad since → 422.
    bad = await c.get(f"{PUBLIC}/moments", params={"since": "yesterday"})
    assert bad.status_code == 422


async def test_moments_validation(client):
    c, factory = client
    hid = await _seed_hearing(factory)

    # Unknown hearing 404s on read and write.
    assert (await c.get(f"{PUBLIC}/hearings/{uuid.uuid4()}/moments")).status_code == 404
    assert (
        await c.post(f"{ADMIN}/hearings/{uuid.uuid4()}/moments", json={"moments": []})
    ).status_code == 404

    # Inverted time span 422.
    r = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={"moments": [_moment(10_000, end_ms=5_000)]},
    )
    assert r.status_code == 422

    # Inverted segment span 422.
    r = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={"moments": [_moment(seg_start_idx=4, seg_end_idx=1)]},
    )
    assert r.status_code == 422

    # Two speaker identities on one moment 422.
    r = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={"moments": [_moment(legislator_id=str(uuid.uuid4()),
                                  external_speaker_id=str(uuid.uuid4()))]},
    )
    assert r.status_code == 422

    # Characterized-title lint is the GENERATOR's job; the store accepts any
    # non-empty title but rejects an unknown kind / disposition enum.
    r = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={"moments": [_moment(kind="gotcha")]},
    )
    assert r.status_code == 422
    r = await c.post(
        f"{ADMIN}/hearings/{hid}/moments",
        json={"moments": [_moment(kind="disposition", disposition="crushed")]},
    )
    assert r.status_code == 422
