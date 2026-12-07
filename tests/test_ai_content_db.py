"""DB-integration tests for the core moments + cited recaps pass
(specs/core-ai-content.md).

The model is stubbed; everything else is real: selection, the budget ledger,
the gates, the writes (moments tagged source='core'), the flags, the hand-off
check, and the public reads (/hearings/{id}/recap, /hearings has_recap,
/ai/status).

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).
"""
from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

PUBLIC = "/api/modules/media"
EXT = uuid.UUID("33333333-3333-3333-3333-333333333333")


@pytest.fixture
async def env(monkeypatch):
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401
    from legtrack_media.ai_content import budget, handoff, sweep
    from legtrack_media.db import Base, get_session
    from legtrack_media.main import app

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(eng, expire_on_commit=False)

    @asynccontextmanager
    async def scope():
        async with factory() as db:
            try:
                yield db
                await db.commit()
            except Exception:
                await db.rollback()
                raise

    monkeypatch.setattr(sweep, "session_scope", scope)
    monkeypatch.setattr(handoff, "session_scope", scope)

    async def not_in_session(jurisdiction="AR"):
        return False

    monkeypatch.setattr(budget, "in_session", not_in_session)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


TEXTS = [
    "We will call the meeting to order. First up is House Bill 1004.",
    "Thank you, Mr. Chair. HB 1004 changes the appeals deadline from 30 days to 45 days.",
    "It gives families more time to file an appeal with the department.",
    "Motion for a do pass. All in favor say aye. The bill passes.",
]


async def seed(factory, *, title="HOUSE COMMITTEE ON PUBLIC HEALTH", hearing_date=None, status="matched",
               jurisdiction="AR"):
    from legtrack_media.models import ExternalSpeaker, Hearing, TranscriptSegment

    async with factory() as s:
        if (await s.get(ExternalSpeaker, EXT)) is None:
            s.add(ExternalSpeaker(id=EXT, display_name="Paula Stone", display_name_normalized="paula stone"))
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status=status, jurisdiction=jurisdiction,
            title=title, date=hearing_date or datetime.now(UTC).date(),
            video_url="https://cdn.example/h.mp4", duration_ms=200_000,
        )
        s.add(h)
        await s.flush()
        for i, text in enumerate(TEXTS):
            s.add(TranscriptSegment(
                hearing_id=h.id, idx=i, diarization_label="B" if i in (1, 2) else "A",
                start_ms=i * 15_000, end_ms=i * 15_000 + 14_000, text=text,
                external_speaker_id=EXT if i in (1, 2) else None,
                source_method="manual" if i in (1, 2) else "unknown",
            ))
        await s.commit()
        return h.id


def stub(calls):
    from legtrack_media.ai_content.llm import Completion

    async def complete(model, transcript, instruction, max_tokens):
        calls.append((model, instruction[:40]))
        assert "[1] 0:15 Paula Stone:" in transcript
        if "notable moments" in instruction:
            body = {"moments": [
                {"title": "Testimony on the appeals deadline", "kind": "testimony", "bill": "HB1004",
                 "start_seg": 1, "end_seg": 2, "score": 0.9, "why": "x"},
                {"title": "Vote on the bill", "kind": "disposition", "bill": "HB1004", "disposition": "passed",
                 "start_seg": 3, "end_seg": 3, "score": 0.8},
            ]}
        else:
            body = {"sentences": [
                {"text": "The committee took up House Bill 1004.", "segs": [0]},
                {"text": "Paula Stone said HB 1004 changes the appeals deadline from 30 days to 45 days.", "segs": [1]},
                {"text": "The committee gave the bill a do pass recommendation.", "segs": [3]},
            ]}
        return Completion(text=json.dumps(body), model=model, cost_usd=0.01, prompt_tokens=900, completion_tokens=200)

    return complete


async def test_sweep_writes_core_moments_and_cited_recap(env):
    from sqlalchemy import select

    from legtrack_media.ai_content import sweep
    from legtrack_media.models import AiSpend, Hearing, HearingMoment, HearingRecap

    c, factory = env
    hid = await seed(factory)
    calls: list = []
    res = await sweep.run_sweep(5, complete=stub(calls))
    assert res.moments_stored == 1 and res.recaps_stored == 1, res
    assert len(calls) == 2

    async with factory() as s:
        ms = list((await s.execute(select(HearingMoment).where(HearingMoment.hearing_id == hid)
                                   .order_by(HearingMoment.idx))).scalars())
        # The disposition moment is 14s of one segment, kept; testimony is named.
        assert [m.source for m in ms] == ["core", "core"]
        assert ms[0].external_speaker_id == EXT and ms[0].bill == "HB1004"
        assert ms[0].quote.startswith("Thank you, Mr. Chair.")
        recap = (await s.execute(select(HearingRecap).where(HearingRecap.hearing_id == hid))).scalar_one()
        assert len(recap.sentences) == 3
        spend = list((await s.execute(select(AiSpend))).scalars())
        assert {a.task for a in spend} == {"moments", "recap"}
        flags = (await s.get(Hearing, hid)).post_processing_flags["ai_content"]
        assert flags["moments"]["status"] == "stored" and flags["recap"]["status"] == "stored"

    body = (await c.get(f"{PUBLIC}/hearings/{hid}/recap")).json()
    assert body["label"] == "AI summary"
    assert body["sentences"][1]["citations"] == [{"seg_idx": 1, "start_ms": 15_000, "end_ms": 29_000}]
    item = next(h for h in (await c.get(f"{PUBLIC}/hearings")).json()["hearings"] if h["hearing_id"] == str(hid))
    assert item["has_recap"] is True and item["has_moments"] is True
    moments_body = (await c.get(f"{PUBLIC}/hearings/{hid}/moments")).json()
    assert [m["title"] for m in moments_body["moments"]] == ["Testimony on the appeals deadline", "Vote on the bill"]

    # A second sweep finds nothing to do and spends nothing.
    res2 = await sweep.run_sweep(5, complete=stub(calls))
    assert res2.considered == 0 and len(calls) == 2


async def test_sweep_skips_legacy_moments_local_and_old(env):
    from legtrack_media.ai_content import sweep
    from legtrack_media.models import LOCAL_JURISDICTION, HearingMoment

    _, factory = env
    legacy = await seed(factory)
    async with factory() as s:
        s.add(HearingMoment(hearing_id=legacy, idx=0, start_ms=0, end_ms=20_000, seg_start_idx=0,
                            seg_end_idx=1, title="Legacy", kind="other", quote="q"))
        await s.commit()
    await seed(factory, jurisdiction=LOCAL_JURISDICTION)
    old = await seed(factory, hearing_date=date.today() - timedelta(days=60))
    await seed(factory, title="ARKANSAS BOYS STATE MOCK SESSION")

    calls: list = []
    await sweep.run_sweep(10, complete=stub(calls))
    async with factory() as s:
        from sqlalchemy import func, select

        from legtrack_media.models import Hearing, HearingRecap
        legacy_sources = (await s.execute(select(HearingMoment.source).where(HearingMoment.hearing_id == legacy))).scalars().all()
        assert legacy_sources == ["legacy"]  # never duplicated
        assert (await s.execute(select(func.count()).select_from(HearingRecap).where(HearingRecap.hearing_id == old))).scalar() == 0
        old_flags = (await s.get(Hearing, old)).post_processing_flags["ai_content"]
        assert old_flags["moments"]["status"] == "stored" and "recap" not in old_flags
        local = (await s.execute(select(Hearing).where(Hearing.jurisdiction == LOCAL_JURISDICTION))).scalar_one()
        assert "ai_content" not in (local.post_processing_flags or {})
        mock = (await s.execute(select(Hearing).where(Hearing.title.like("%BOYS STATE%")))).scalar_one()
        assert mock.post_processing_flags["ai_content"]["moments"]["status"] == "non_official"
    # Legacy hearing: recap only (1 call); old hearing: moments only (1 call).
    assert sorted("recap" if "recap" in t else "moments" for _, t in calls) == ["moments", "recap"]


async def test_budget_stops_cleanly(env, monkeypatch):
    from sqlalchemy import func, select

    from legtrack_media.ai_content import budget, sweep
    from legtrack_media.models import AiSpend, HearingMoment, HearingRecap

    c, factory = env
    hid = await seed(factory)
    async with factory() as s:
        s.add(AiSpend(feature=budget.FEATURE, task="recap", model="m", cost_usd=1.999))
        await s.commit()
    calls: list = []
    res = await sweep.run_sweep(5, complete=stub(calls))
    assert res.budget_stopped and calls == []
    async with factory() as s:
        assert (await s.execute(select(func.count()).select_from(HearingMoment))).scalar() == 0
        assert (await s.execute(select(func.count()).select_from(HearingRecap))).scalar() == 0
    st = (await c.get(f"{PUBLIC}/ai/status")).json()
    assert st["budget"]["status"] == "near" and st["budget"]["season"] == "interim"
    assert (await c.get(f"{PUBLIC}/hearings/{hid}/recap")).json()["sentences"] == []


async def test_backfill_leaves_the_rest_of_the_budget_to_new_hearings(env):
    from sqlalchemy import func, select

    from legtrack_media.ai_content import budget, sweep
    from legtrack_media.models import AiSpend, HearingMoment

    _, factory = env
    new = await seed(factory)
    old = await seed(factory, hearing_date=date.today() - timedelta(days=60))
    # Monday's backlog has already spent the backfill half of the $2 interim budget.
    async with factory() as s:
        s.add(AiSpend(feature=budget.FEATURE, task="moments", model="m", cost_usd=0.99))
        await s.commit()
    calls: list = []
    res = await sweep.run_sweep(5, complete=stub(calls))
    assert res.moments_stored == 1 and res.recaps_stored == 1 and res.budget_stopped, res
    async with factory() as s:
        count = select(func.count()).select_from(HearingMoment)
        assert (await s.execute(count.where(HearingMoment.hearing_id == new))).scalar() == 2
        assert (await s.execute(count.where(HearingMoment.hearing_id == old))).scalar() == 0


async def test_sweep_holds_a_lock_across_instances(env):
    from sqlalchemy import text

    from legtrack_media.ai_content import sweep

    _, factory = env
    await seed(factory)
    calls: list = []
    async with factory() as other:
        await other.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": sweep.SWEEP_LOCK_KEY})
        res = await sweep.run_sweep(5, complete=stub(calls))
        await other.rollback()
    assert res.notes == ["another sweep is running"] and calls == []
    res = await sweep.run_sweep(5, complete=stub(calls))
    assert res.recaps_stored == 1 and len(calls) == 2


async def test_handoff_check_and_streak(env):
    from sqlalchemy import update

    from legtrack_media.ai_content import handoff, sweep
    from legtrack_media.models import Hearing

    c, factory = env
    covered = await seed(factory)
    waiting = await seed(factory)
    day = date(2026, 10, 20)
    start, _end = handoff.chicago_day_bounds(day)
    async with factory() as s:
        await s.execute(update(Hearing).where(Hearing.id.in_([covered, waiting]))
                        .values(ingest_status_at=start + timedelta(hours=3)))
        await s.commit()
    await sweep.process_hearing(
        await _get(factory, covered), stub([]), sweep.SweepResult()
    )
    async with factory() as s:
        row = await handoff.run_check(s, day)
        await s.commit()
    assert (row.eligible, row.covered, row.clean) == (2, 1, False)
    assert row.detail["uncovered"] == [str(waiting)]
    assert row.detail["sources"] == {"core": 1}

    async with factory() as s:
        await handoff.run_check(s, day - timedelta(days=1))  # empty day: clean
        await s.commit()
        st = await handoff.streak(s)
    assert st["clean_days"] == 0 and st["latest_clean"] is False
    status = (await c.get(f"{PUBLIC}/ai/status")).json()
    assert status["handoff"]["latest_date"] == "2026-10-20"
    assert status["last_call_at"] is not None


async def _get(factory, hid):
    from legtrack_media.models import Hearing

    async with factory() as s:
        return await s.get(Hearing, hid)
