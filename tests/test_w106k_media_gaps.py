"""Wave 106K-B: media gaps from the 2026-12-08 forensic audit.

- `MomentOut.thumbnail_url` was always null (`_thumb()` was never called).
- Operator-hidden bills (platform hide_bill) leaked through every media route.
- Post-meeting latency (W106B spec section 4): stage events with p50/p90,
  the `updated_since` cursor, today-first queues, the moments fast path
  after speaker attribution, the 45-minute live handoff ceiling and the
  AssemblyAI completion webhook.

Pure tests always run. DB tests are SKIPPED unless MEDIA_TEST_DATABASE_URL is
set (see test_moments_db.py for the one-line Postgres).
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta

import pytest

from legtrack_media import hidden_bills, keyframes, stages
from legtrack_media.config import Settings, get_settings

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")

PUBLIC = "/api/modules/media"
CDN_MP4 = "https://arkleg-state.b-cdn.net/h-123.mp4"


# ---------------------------------------------------------------------------
# Pure
# ---------------------------------------------------------------------------


def test_live_handoff_ceiling_is_45_minutes():
    assert Settings.model_fields["live_handoff_wait_minutes"].default == 45


def test_parse_hidden_refs_and_year_window():
    hidden = hidden_bills.parse_refs(["2027R:SB1", "bill:2026f:hb 2", "nonsense", 7])
    assert hidden_bills.HiddenBill("SB1", 2027) in hidden
    assert len(hidden) == 1  # "hb 2" is not a measure number; junk is ignored
    assert hidden_bills.is_hidden("SB 1", date(2027, 2, 1), hidden)
    assert hidden_bills.is_hidden("sb1", date(2026, 12, 9), hidden)  # prefiled, interim hearing
    assert hidden_bills.is_hidden("SB1", None, hidden)  # undated: a leak costs more than a gap
    assert not hidden_bills.is_hidden("SB1", date(2025, 3, 1), hidden)  # another biennium
    assert not hidden_bills.is_hidden("SB11", date(2027, 2, 1), hidden)
    assert not hidden_bills.is_hidden(None, date(2027, 2, 1), hidden)


def test_hidden_list_fails_open_with_the_last_good_read(monkeypatch):
    calls = {"n": 0}

    async def first_ok_then_down():
        calls["n"] += 1
        return hidden_bills.parse_refs(["2027R:SB1"]) if calls["n"] == 1 else None

    hidden_bills.reset_cache()
    monkeypatch.setattr(hidden_bills, "_fetch", first_ok_then_down)
    got = asyncio.run(hidden_bills.hidden_bills())
    assert hidden_bills.HiddenBill("SB1", 2027) in got
    hidden_bills._state["at"] = 0.000001  # force a re-read
    assert asyncio.run(hidden_bills.hidden_bills()) == got  # platform down: last list kept


def test_thumbnail_url_is_absolute_only_with_an_https_base(monkeypatch):
    hid = uuid.uuid4()
    s = get_settings()
    monkeypatch.setattr(s, "media_public_base_url", "")
    assert keyframes.url_for(hid, 3) == f"/api/modules/media/hearings/{hid}/moments/3/keyframe.jpg"
    monkeypatch.setattr(s, "media_public_base_url", "https://media.example.org/")
    assert keyframes.url_for(hid, 3) == (
        f"https://media.example.org/api/modules/media/hearings/{hid}/moments/3/keyframe.jpg"
    )
    monkeypatch.setattr(s, "media_public_base_url", "http://insecure.example.org")
    assert keyframes.url_for(hid, 3).startswith("/api/")


def test_percentile_and_stage_latency():
    assert stages.percentile([], 0.5) is None
    assert stages.percentile([10.0], 0.9) == 10.0
    assert stages.percentile([0.0, 10.0, 20.0, 30.0, 40.0], 0.5) == 20.0
    assert stages.percentile([0.0, 10.0], 0.9) == pytest.approx(9.0)
    t0 = datetime(2027, 1, 20, 15, 0, tzinfo=UTC)
    events = {
        "a": {"live_ended": t0, "ready": t0 + timedelta(minutes=30),
              "transcript_ready": t0 + timedelta(minutes=40)},
        "b": {"live_ended": t0, "ready": t0 + timedelta(minutes=10),
              "transcript_ready": t0 + timedelta(minutes=50)},
        # Not heard live: anchored at its earliest stage.
        "c": {"ready": t0, "transcript_ready": t0 + timedelta(minutes=20)},
    }
    by = {s.stage: s for s in stages.compute_latency(events)}
    assert by["ready"].hearings == 3
    assert by["ready"].since_anchor_p50_s == 600.0  # 0, 10, 30 minutes
    assert by["transcript_ready"].since_anchor_p50_s == 2400.0  # 20, 40, 50 minutes
    assert by["transcript_ready"].from_previous_p50_s == 1200.0  # 10, 20, 40 minutes
    assert by["moments_done"].hearings == 0 and by["moments_done"].since_anchor_p90_s is None


def test_webhook_fields_are_sent_only_with_an_https_url_and_a_secret(monkeypatch):
    from legtrack_media import transcription, worker
    from legtrack_media.transcription import AssemblyAIClient

    captured: dict = {}

    class _Resp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"id": "job-1"}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            captured.clear()
            captured.update(json)
            return _Resp()

    monkeypatch.setattr(transcription.httpx, "AsyncClient", _Client)
    c = AssemblyAIClient("k")
    asyncio.run(c.submit("https://cdn.example/a.mp3", webhook_url="https://m.example/hook", webhook_secret="s3"))
    assert captured["webhook_url"] == "https://m.example/hook"
    assert captured["webhook_auth_header_name"] == transcription.WEBHOOK_HEADER
    assert captured["webhook_auth_header_value"] == "s3"
    asyncio.run(c.submit("https://cdn.example/a.mp3", webhook_url="http://m.example/hook", webhook_secret="s3"))
    assert "webhook_url" not in captured
    asyncio.run(c.submit("https://cdn.example/a.mp3"))
    assert "webhook_url" not in captured

    class S:
        assemblyai_webhook_url = "https://m.example/hook"
        assemblyai_webhook_secret = ""

    assert worker._webhook_kwargs(S) == {}
    S.assemblyai_webhook_secret = "s3"
    assert worker._webhook_kwargs(S) == {"webhook_url": "https://m.example/hook", "webhook_secret": "s3"}


def test_today_first_uses_the_legislatures_day():
    from legtrack_media import worker

    expr = worker.today_first(date(2027, 1, 20))
    assert "CASE" in str(expr).upper()
    assert worker.LEGISLATURE_TZ.key == "America/Chicago"


def test_moments_fast_path_starts_a_background_task(monkeypatch):
    from legtrack_media import worker

    seen: list = []

    async def fake(hid):
        seen.append(hid)
        from legtrack_media.ai_content.sweep import SweepResult

        return SweepResult()

    monkeypatch.setattr(worker, "run_moments_fast_path", fake)
    monkeypatch.setattr(worker, "AI_CONTENT_ENABLED", True)
    monkeypatch.setattr(worker, "MOMENTS_FAST_PATH", True)
    hid = uuid.uuid4()

    async def go():
        task = worker._start_moments_fast_path(hid)
        assert task is not None
        await task

    asyncio.run(go())
    assert seen == [hid]
    monkeypatch.setattr(worker, "MOMENTS_FAST_PATH", False)
    assert worker._start_moments_fast_path(hid) is None


# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------


@pytest.fixture
async def factory():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401 - register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield async_sessionmaker(eng, expire_on_commit=False)
    finally:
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
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c
    app.dependency_overrides.clear()


async def _hearing(factory, *, video_url=CDN_MP4, on=None, status="matched", juris="AR", **kw):
    from legtrack_media.models import Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status=status, jurisdiction=juris,
            title="Senate Example Committee", date=on or date(2027, 1, 20), video_url=video_url,
            duration_ms=3_600_000, **kw,
        )
        s.add(h)
        await s.flush()
        s.add(TranscriptSegment(hearing_id=h.id, idx=0, diarization_label="A", start_ms=0,
                                end_ms=8_000, text="hello", source_method="unknown"))
        await s.commit()
        return h.id


async def _moments(factory, hid, bills):
    from legtrack_media.models import HearingMoment

    async with factory() as s:
        for i, bill in enumerate(bills):
            s.add(HearingMoment(
                hearing_id=hid, idx=i, start_ms=10_000 + i * 60_000, end_ms=50_000 + i * 60_000,
                seg_start_idx=0, seg_end_idx=0, title=f"Discussion {bill or 'general'}",
                kind="bill_discussion" if bill else "other", bill=bill, quote="hello", score=0.5,
                source_method="unknown",
            ))
        await s.commit()


def _hide(monkeypatch, *refs):
    async def fetch():
        return hidden_bills.parse_refs(list(refs))

    hidden_bills.reset_cache()
    monkeypatch.setattr(hidden_bills, "_fetch", fetch)


@needs_db
async def test_moment_thumbnail_url_is_set_when_the_recording_is_playable(client, factory):
    playable = await _hearing(factory)
    not_playable = await _hearing(factory, video_url="https://example.org/h.mp4")
    await _moments(factory, playable, ["HB1004"])
    await _moments(factory, not_playable, ["HB1005"])

    body = (await client.get(f"{PUBLIC}/hearings/{playable}/moments")).json()
    assert body["moments"][0]["thumbnail_url"] == keyframes.path_for(playable, 0)
    body = (await client.get(f"{PUBLIC}/hearings/{not_playable}/moments")).json()
    assert body["moments"][0]["thumbnail_url"] is None

    feed = (await client.get(f"{PUBLIC}/moments")).json()["moments"]
    by_hearing = {m["hearing_id"]: m["thumbnail_url"] for m in feed}
    assert by_hearing[str(playable)] == keyframes.path_for(playable, 0)
    assert by_hearing[str(not_playable)] is None


@needs_db
async def test_hidden_bill_moments_and_chapters_leave_every_media_read(client, factory, monkeypatch):
    from legtrack_media.models import HearingChapter

    hid = await _hearing(factory, on=date(2027, 1, 20))
    old = await _hearing(factory, on=date(2025, 2, 1))  # another biennium's SB1
    await _moments(factory, hid, ["SB1", "HB2", None])
    await _moments(factory, old, ["SB1"])
    async with factory() as s:
        for i, bill in enumerate(["SB1", "HB2"]):
            s.add(HearingChapter(hearing_id=hid, idx=i, label=f"{bill} discussion", bill=bill,
                                 offset_s=i * 600, source="sliq"))
        await s.commit()

    _hide(monkeypatch, "2027R:SB1")
    moments = (await client.get(f"{PUBLIC}/hearings/{hid}/moments")).json()["moments"]
    assert [m["bill"] for m in moments] == ["HB2", None]
    chapters = (await client.get(f"{PUBLIC}/hearings/{hid}/chapters")).json()["chapters"]
    assert [c["bill"] for c in chapters] == ["HB2"]

    feed = (await client.get(f"{PUBLIC}/moments")).json()
    assert feed["total"] == 3
    assert sorted((m["hearing_id"], m["bill"] or "") for m in feed["moments"]) == sorted(
        [(str(hid), "HB2"), (str(hid), ""), (str(old), "SB1")]
    )
    by_bill = (await client.get(f"{PUBLIC}/moments", params={"bill": "sb1"})).json()
    assert [m["hearing_id"] for m in by_bill["moments"]] == [str(old)]

    hits = (
        await client.post("/internal/search", json={"q": "Discussion", "types": ["moments"]})
    ).json()["moments"]["keyword"]
    found = sorted((m["hearing_id"], m["bill"] or "") for m in hits)
    assert (str(hid), "SB1") not in found
    assert (str(hid), "HB2") in found and (str(old), "SB1") in found


@needs_db
async def test_stage_events_route_stats_and_ready(client, factory):
    hid = await _hearing(factory, status="downloaded")
    from legtrack_media.models import Hearing

    async with factory() as s:
        key = (await s.get(Hearing, hid)).arkleg_hearing_id
    t0 = datetime.now(UTC) - timedelta(minutes=50)
    r = await client.post(f"/internal/hearings/{key}/stage",
                          json={"stage": "live_ended", "at": t0.isoformat()})
    assert r.status_code == 200 and r.json()["recorded"] is True
    # The first arrival is kept.
    r = await client.post(f"/internal/hearings/{hid}/stage", json={"stage": "live_ended"})
    assert r.json()["recorded"] is False
    assert (await client.post(f"/internal/hearings/{hid}/stage", json={"stage": "bogus"})).status_code == 422
    assert (await client.post("/internal/hearings/nope/stage", json={"stage": "ready"})).status_code == 404
    # A future time is clamped to now, never poisoning the stats.
    future = (datetime.now(UTC) + timedelta(days=3)).isoformat()
    await client.post(f"/internal/hearings/{hid}/stage", json={"stage": "vod_final", "at": future})

    # /ready records its own stage.
    ready = await client.post("/internal/hearings/ready", json={
        "arkleg_hearing_id": key, "video_url": CDN_MP4, "audio_url": "https://arkleg-state.b-cdn.net/h.mp3",
    })
    assert ready.status_code == 200, ready.text

    view = (await client.get(f"{PUBLIC}/hearings/{hid}/stages")).json()
    got = {s["stage"]: s for s in view["stages"]}
    assert set(got) == {"live_ended", "vod_final", "ready"}
    assert got["live_ended"]["seconds_since_anchor"] == 0.0
    assert 2900 <= got["ready"]["seconds_since_anchor"] <= 3100
    assert datetime.fromisoformat(got["vod_final"]["at"]) <= datetime.now(UTC)
    assert "transcript_ready" in view["missing"]

    lat = (await client.get("/internal/stats/stages", params={"days": 7})).json()
    ready_row = next(s for s in lat["stages"] if s["stage"] == "ready")
    assert ready_row["hearings"] == 1 and 2900 <= ready_row["since_anchor_p50_s"] <= 3100
    stats = (await client.get("/internal/stats")).json()
    assert stats["stage_latency"]["hearings"] == 1


@needs_db
async def test_stages_view_needs_the_service_token(factory, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.db import get_session
    from legtrack_media.main import app

    hid = await _hearing(factory)

    async def _override_session():
        async with factory() as s:
            yield s

    monkeypatch.setattr(get_settings(), "media_api_internal_token", "svc-token")
    app.dependency_overrides[get_session] = _override_session
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            assert (await c.get(f"{PUBLIC}/hearings/{hid}/stages")).status_code == 401
            ok = await c.get(f"{PUBLIC}/hearings/{hid}/stages",
                             headers={"Authorization": "Bearer svc-token"})
            assert ok.status_code == 200
    finally:
        app.dependency_overrides.clear()


@needs_db
async def test_updated_since_returns_only_hearings_that_moved(client, factory):
    from legtrack_media.models import Hearing

    quiet = await _hearing(factory)
    moved = await _hearing(factory)
    fresh_moments = await _hearing(factory)
    async with factory() as s:
        for hid in (quiet, moved, fresh_moments):
            h = await s.get(Hearing, hid)
            h.ingest_status_at = datetime.now(UTC) - timedelta(days=2)
        await s.commit()
    first = (await client.get(f"{PUBLIC}/hearings")).json()
    cursor = first["as_of"]
    assert cursor is not None

    async with factory() as s:
        await stages.record(s, moved, "speaker_v2_done")
        await s.commit()
    await _moments(factory, fresh_moments, ["HB9"])

    changed = (await client.get(f"{PUBLIC}/hearings", params={"updated_since": cursor})).json()
    assert {h["hearing_id"] for h in changed["hearings"]} == {str(moved), str(fresh_moments)}
    assert changed["total"] == 2
    zulu = cursor.replace("+00:00", "Z")
    assert (await client.get(f"{PUBLIC}/hearings", params={"updated_since": zulu})).json()["total"] == 2
    feed = (await client.get(f"{PUBLIC}/moments", params={"updated_since": cursor})).json()
    assert {m["hearing_id"] for m in feed["moments"]} == {str(fresh_moments)}
    assert feed["as_of"] is not None
    bad = await client.get(f"{PUBLIC}/hearings", params={"updated_since": "yesterday"})
    assert bad.status_code == 422


@needs_db
async def test_assemblyai_webhook_verifies_its_secret_and_wakes_the_worker(factory, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media import worker
    from legtrack_media.db import get_session
    from legtrack_media.main import app
    from legtrack_media.models import Hearing
    from legtrack_media.transcription import WEBHOOK_HEADER

    hid = await _hearing(factory, status="downloaded", assemblyai_transcript_id="job-77")

    async def _override_session():
        async with factory() as s:
            yield s

    @asynccontextmanager
    async def _scope():
        async with factory() as s:
            yield s
            await s.commit()

    monkeypatch.setattr(worker, "session_scope", _scope)
    s = get_settings()
    app.dependency_overrides[get_session] = _override_session
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            body = {"transcript_id": "job-77", "status": "completed"}
            monkeypatch.setattr(s, "assemblyai_webhook_secret", "")
            assert (await c.post("/internal/assemblyai/webhook", json=body)).status_code == 503
            monkeypatch.setattr(s, "assemblyai_webhook_secret", "hook-secret")
            assert (await c.post("/internal/assemblyai/webhook", json=body)).status_code == 401
            # The internal service token is not the webhook's credential.
            r = await c.post("/internal/assemblyai/webhook", json=body,
                             headers={"Authorization": "Bearer hook-secret"})
            assert r.status_code == 401
            since = datetime.now(UTC) - timedelta(seconds=1)
            assert await worker.webhook_waiting(since) is False
            ok = await c.post("/internal/assemblyai/webhook", json=body, headers={WEBHOOK_HEADER: "hook-secret"})
            assert ok.status_code == 200 and ok.json() == {"ok": True, "queued": True}
            assert await worker.webhook_waiting(since) is True
            # Idempotent: an unknown or finished job changes nothing and still answers 200.
            other = await c.post("/internal/assemblyai/webhook", json={"transcript_id": "job-x"},
                                 headers={WEBHOOK_HEADER: "hook-secret"})
            assert other.json() == {"ok": True, "queued": False}
    finally:
        app.dependency_overrides.clear()
    async with factory() as db:
        flags = (await db.get(Hearing, hid)).post_processing_flags
    assert flags["assemblyai_job"]["webhook_status"] == "completed"


@needs_db
async def test_queues_take_todays_hearings_first_and_wait_for_audio(factory, monkeypatch):
    from legtrack_media import worker
    from legtrack_media.models import Hearing

    today = worker.today_local()
    async with factory() as s:
        rows = {
            "backlog": Hearing(arkleg_hearing_id=f"b-{uuid.uuid4()}", ingest_status="downloaded",
                               date=today - timedelta(days=9), audio_url="https://c.example/a.mp3",
                               ingest_status_at=datetime.now(UTC) - timedelta(days=9)),
            "today": Hearing(arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="downloaded",
                             date=today, audio_url="https://c.example/b.mp3",
                             ingest_status_at=datetime.now(UTC)),
            "video_first": Hearing(arkleg_hearing_id=f"v-{uuid.uuid4()}", ingest_status="downloaded",
                                   date=today, audio_url=None,
                                   ingest_status_at=datetime.now(UTC) - timedelta(hours=1)),
        }
        s.add_all(rows.values())
        await s.commit()
        ids = {k: v.id for k, v in rows.items()}
    monkeypatch.setattr(get_settings(), "live_handoff_wait_minutes", 45)
    async with factory() as s:
        order = [h.id for h in await worker.load_unsubmitted_hearings(s, 10)]
    assert order == [ids["today"], ids["backlog"]]  # no audio yet: waits, never fails
    async with factory() as s:
        first = await worker.load_hearing_by_status(s, ["downloaded"])
    assert first.id in (ids["today"], ids["video_first"])


@needs_db
async def test_moments_fast_path_follows_the_sweep_rules(factory, monkeypatch):
    from legtrack_media.ai_content import sweep

    @asynccontextmanager
    async def _scope():
        async with factory() as s:
            yield s
            await s.commit()

    calls: list = []

    async def fake_sweep(limit, **kw):
        calls.append((limit, kw))
        return sweep.SweepResult(considered=1)

    monkeypatch.setattr(sweep, "session_scope", _scope)
    monkeypatch.setattr(sweep, "run_sweep", fake_sweep)
    monkeypatch.setattr(get_settings(), "ai_content_jurisdictions", "AR")
    ready = await _hearing(factory, status="matched")
    no_video = await _hearing(factory, status="matched", video_url=None)
    local = await _hearing(factory, status="matched", juris="LOCAL")
    unmatched = await _hearing(factory, status="transcribing")

    out = await sweep.run_fast_path(ready)
    assert out.considered == 1
    assert calls == [(1, {"hearing_id": ready, "complete": None, "force": False})]
    for hid in (no_video, local, unmatched):
        res = await sweep.run_fast_path(hid)
        assert res.notes == ["not eligible"]
    assert len(calls) == 1
