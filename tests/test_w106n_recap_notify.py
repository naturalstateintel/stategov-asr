"""Wave 106N: the sweep tells platform-api when a cited recap is stored, so
the people covering the hearing get it (ai_content/recap_notify.py).

Pure tests always run. The sweep test is SKIPPED unless MEDIA_TEST_DATABASE_URL
is set (see test_ai_content_db.py). Nothing here reaches the network.
"""
from __future__ import annotations

import os
import uuid
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from legtrack_media.ai_content import recap_notify
from legtrack_media.config import Settings

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")

TOKEN = "suite-service-token-" + "x" * 20
MEETING = uuid.UUID("44444444-4444-4444-4444-444444444444")
SENTENCES = [
    {"text": "The committee took up House Bill 1004.",
     "citations": [{"seg_idx": 100, "start_ms": 0, "end_ms": 14_000}]},
    {"text": "The committee gave the bill a do pass recommendation.",
     "citations": [{"seg_idx": 103, "start_ms": 45_000, "end_ms": 59_000}, {"seg_idx": 104, "start_ms": -1}]},
]


def hearing(**over) -> SimpleNamespace:
    base = dict(
        id=uuid.UUID("55555555-5555-5555-5555-555555555555"), title="HOUSE COMMITTEE ON PUBLIC HEALTH",
        date=datetime.now(UTC).date(), sliq_content_id="24680", platform_scheduled_meeting_id=MEETING,
        arkleg_hearing_id=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


@pytest.fixture
def posts(monkeypatch):
    seen: list[dict] = []

    async def post(url: str, payload: dict, token: str) -> int:
        seen.append({"url": url, "payload": payload, "token": token})
        return 200

    monkeypatch.setattr(recap_notify, "_post", post)
    return seen


def configure(monkeypatch, **over):
    values = {"platform_service_token": TOKEN, "platform_api_base": "https://platform.example.test/",
              "recap_notify_max_age_days": 3, **over}
    monkeypatch.setattr(recap_notify, "get_settings", lambda: SimpleNamespace(**values))


def test_settings_default_to_off():
    assert Settings.model_fields["platform_service_token"].default == ""
    assert Settings.model_fields["recap_notify_max_age_days"].default == 3


def test_payload_carries_every_hearing_id_the_cited_lines_and_the_measures():
    body = recap_notify.build_payload(hearing(), SENTENCES, ["HB1004", "hb 1004", None, "SB 10", "tabled", 7])
    assert body == {
        "hearing_id": "55555555-5555-5555-5555-555555555555",
        "hearing_keys": ["24680", str(MEETING)],
        "committee_name": "HOUSE COMMITTEE ON PUBLIC HEALTH",
        "meeting_date": datetime.now(UTC).date().isoformat(),
        "sentences": [
            {"text": SENTENCES[0]["text"], "citations": [{"start_ms": 0}]},
            {"text": SENTENCES[1]["text"], "citations": [{"start_ms": 45_000}]},
        ],
        "bills_discussed": ["HB1004", "SB10"],
    }


async def test_a_fresh_recap_is_posted_with_the_service_token(monkeypatch, posts):
    configure(monkeypatch)
    assert await recap_notify.notify_recap_ready(hearing(), SENTENCES, ["HB1004"]) is True
    (sent,) = posts
    assert sent["url"] == "https://platform.example.test/api/internal/media/recap-ready"
    assert sent["token"] == TOKEN
    assert sent["payload"]["bills_discussed"] == ["HB1004"]


@pytest.mark.parametrize("token", ["", "   ", "too-short"])
async def test_nothing_is_posted_without_a_real_token(monkeypatch, posts, token):
    configure(monkeypatch, platform_service_token=token)
    assert await recap_notify.notify_recap_ready(hearing(), SENTENCES, []) is False
    assert posts == []


@pytest.mark.parametrize("base", ["http://platform.example.test", "http://localhost.evil.tld", "https://"])
async def test_nothing_is_posted_to_an_unsafe_endpoint(monkeypatch, posts, base):
    configure(monkeypatch, platform_api_base=base)
    assert await recap_notify.notify_recap_ready(hearing(), SENTENCES, []) is False
    assert posts == []


@pytest.mark.parametrize("on", [None, date(2025, 3, 1), datetime.now(UTC).date() - timedelta(days=4)])
async def test_a_backfilled_recap_of_an_old_hearing_is_not_announced(monkeypatch, posts, on):
    configure(monkeypatch)
    assert await recap_notify.notify_recap_ready(hearing(date=on), SENTENCES, ["HB1004"]) is False
    assert posts == []


async def test_a_failing_platform_is_logged_and_never_raises(monkeypatch, caplog):
    configure(monkeypatch)

    async def refused(url, payload, token):
        return 503

    monkeypatch.setattr(recap_notify, "_post", refused)
    assert await recap_notify.notify_recap_ready(hearing(), SENTENCES, []) is False

    async def broken(url, payload, token):
        raise RuntimeError(f"connect failed carrying {token}")

    monkeypatch.setattr(recap_notify, "_post", broken)
    with caplog.at_level("WARNING", logger="media.ai_content.recap_notify"):
        assert await recap_notify.notify_recap_ready(hearing(), SENTENCES, []) is False
    assert "RuntimeError" in caplog.text and TOKEN not in caplog.text


@needs_db
async def test_sweep_announces_a_stored_recap_once(monkeypatch):
    from contextlib import asynccontextmanager

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401
    from legtrack_media.ai_content import budget, sweep
    from legtrack_media.db import Base
    from tests.test_ai_content_db import seed, stub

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

    async def not_in_session(jurisdiction="AR"):
        return False

    monkeypatch.setattr(sweep, "session_scope", scope)
    monkeypatch.setattr(budget, "in_session", not_in_session)
    told: list[tuple] = []

    async def notify(hearing, sentences, bills):
        told.append((hearing.id, sentences, bills))
        raise RuntimeError("the hand-off is down")  # must not undo or fail the sweep

    monkeypatch.setattr(recap_notify, "notify_recap_ready", notify)
    try:
        hid = await seed(factory)
        with pytest.raises(RuntimeError):
            # The real notify never raises; a raising stand-in shows the recap is
            # already committed when the hand-off runs.
            await sweep.run_sweep(5, hearing_id=hid, complete=stub([]))
        async with factory() as s:
            from sqlalchemy import select

            from legtrack_media.models import HearingRecap

            recap = (await s.execute(select(HearingRecap).where(HearingRecap.hearing_id == hid))).scalar_one()
        ((told_id, sentences, bills),) = told
        assert told_id == hid and sentences == recap.sentences and len(sentences) == 3
        assert "HB1004" in bills
        assert all(c["start_ms"] >= 0 for s_ in sentences for c in s_["citations"])

        # A later sweep finds the recap stored and announces nothing.
        async def quiet(hearing, sentences, bills):
            told.append((hearing.id, sentences, bills))
            return True

        monkeypatch.setattr(recap_notify, "notify_recap_ready", quiet)
        await sweep.run_sweep(5, hearing_id=hid, complete=stub([]))
        assert len(told) == 1
    finally:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()
