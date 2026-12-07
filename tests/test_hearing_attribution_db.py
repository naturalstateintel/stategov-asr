"""DB-integration tests for hearing-level attribution on the transcript
endpoint. SKIPPED unless ``MEDIA_TEST_DATABASE_URL`` is set. To run:

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_hearing_attribution_db.py

The pure tests cover the derivation rules; what only a wired request can prove
is (a) the endpoint actually serves the new fields and (b) the change is
additive — every field an existing consumer already read keeps its name, type
and value when the attribution loader yields nothing, which is also what
production does today (session date bounds are unpopulated, so the as-of roster
404s everywhere).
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

BASE = "/api/modules/media"

CHAIR_ID = "11111111-1111-1111-1111-111111111111"
SPONSOR_ID = "33333333-3333-3333-3333-333333333333"
# A third person entirely: the voice already attributed on a segment, so the
# no-leak test can tell "the segment kept its own speaker" apart from "the
# segment picked up the chair or the presenter".
SPEAKER_ID = "77777777-7777-7777-7777-777777777777"

# The transcript payload as an existing consumer knew it before this story.
_PRE_CHANGE_TRANSCRIPT_KEYS = {
    "hearing_id",
    "platform_scheduled_meeting_id",
    "arkleg_hearing_id",
    "sliq_content_id",
    "title",
    "date",
    "video_url",
    "audio_url",
    "duration_ms",
    "content_duration_ms",
    "ingest_status",
    "jurisdiction",
    "summary",
    "summary_model",
    "summary_generated_at",
    "segment_count",
    "segments",
    "turns",
}
BILL_UUID = "44444444-4444-4444-4444-444444444444"
MEETING_UUID = "55555555-5555-5555-5555-555555555555"


@pytest.fixture
async def engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    import legtrack_media.models  # noqa: F401 — register all tables on Base.metadata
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

    from legtrack_media.db import get_session
    from legtrack_media.main import app

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, factory
    app.dependency_overrides.clear()


@pytest.fixture
async def hearing_id(client):
    from legtrack_media.models import Hearing, TranscriptSegment

    _c, factory = client
    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            title="Senate Revenue & Tax",
            committee_id_ext="SEN-REV",
            platform_scheduled_meeting_id=uuid.UUID(MEETING_UUID),
            date=date(2026, 3, 30),
            ingest_status="matched",
            jurisdiction="AR",
        )
        s.add(h)
        await s.flush()
        s.add(
            TranscriptSegment(
                hearing_id=h.id,
                idx=0,
                start_ms=0,
                end_ms=1000,
                text="The committee will come to order",
                source_method="unknown",
            )
        )
        await s.commit()
        return h.id


@pytest.fixture
def platform_ok(monkeypatch):
    """A fully-answering platform. Patched at the fetcher level so no test in
    this file needs a live platform-api."""
    import legtrack_media.platform as platform

    async def members(committee_id_ext, as_of=None, jurisdiction=None):
        assert as_of == "2026-03-30" and jurisdiction == "AR"
        return [
            {
                "legislator_id": CHAIR_ID,
                "arkleg_member_id": "1001",
                "full_name": "Jonathan Dismang",
                "party": "R",
                "chamber": "senate",
                "district": "12",
                "role": "chair",
            }
        ]

    async def detail(meeting_id):
        return {
            "agenda": [
                {
                    "item_order": 1,
                    "bill_subtitle": "AN ACT TO ...",
                    "bill": {
                        "id": BILL_UUID,
                        "bill_id": "HB1001",
                        "title": "An act concerning trailers",
                        "session_code": "2025R",
                    },
                }
            ]
        }

    async def bill(bill_id):
        return {
            "sponsors": [
                {
                    "arkleg_member_id": "2001",
                    "full_name": "Kim Hammer",
                    "party": "R",
                    "chamber": "house",
                    "district": "7",
                    "sponsor_type": "primary",
                }
            ]
        }

    async def legislators(jurisdiction=None, force_refresh=False):
        return [
            {"id": SPONSOR_ID, "arkleg_member_id": "2001", "full_name": "Kim Hammer"},
            {"id": SPEAKER_ID, "arkleg_member_id": "3001", "full_name": "Clarke Tucker"},
        ]

    monkeypatch.setattr(platform, "get_committee_members", members)
    monkeypatch.setattr(platform, "get_hearing_detail", detail)
    monkeypatch.setattr(platform, "get_bill", bill)
    monkeypatch.setattr(platform, "get_legislators", legislators)


@pytest.fixture
def platform_down(monkeypatch):
    import legtrack_media.platform as platform

    async def boom(*args, **kwargs):
        raise RuntimeError("platform unreachable")

    monkeypatch.setattr(platform, "get_committee_members", boom)
    monkeypatch.setattr(platform, "get_hearing_detail", boom)
    monkeypatch.setattr(platform, "get_bill", boom)
    return platform


async def test_transcript_serves_chair_and_agenda(client, hearing_id, platform_ok):
    c, _ = client
    r = await c.get(f"{BASE}/hearings/{hearing_id}/transcript")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chaired_by"]["full_name"] == "Jonathan Dismang"
    assert body["chaired_by"]["legislator_id"] == CHAIR_ID
    assert body["chaired_by"]["source"] == "committee_roster"
    assert len(body["agenda"]) == 1
    item = body["agenda"][0]
    assert item["item_order"] == 1
    assert item["bill_id"] == "HB1001"
    assert item["presented_by"]["full_name"] == "Kim Hammer"
    assert item["presented_by"]["legislator_id"] == SPONSOR_ID
    assert item["presented_by"]["source"] == "bill_sponsor"


async def test_no_name_leaks_onto_a_segment_or_turn(client, hearing_id, platform_ok):
    """The whole point of moving attribution up: no name reaches a segment or a
    turn — neither a name this story derives at the hearing level, nor the
    voice-inferred speaker the segment row itself carries (story 1.3).

    Seeded with an ALREADY-ATTRIBUTED segment on purpose — asserting that an
    unattributed segment is still unattributed would pass with this story's code
    deleted.
    """
    from legtrack_media.models import TranscriptSegment

    c, factory = client
    async with factory() as s:
        s.add(
            TranscriptSegment(
                hearing_id=hearing_id,
                idx=1,
                start_ms=1000,
                end_ms=2000,
                text="Thank you, members.",
                diarization_label="A",
                legislator_id=uuid.UUID(SPEAKER_ID),
                source_method="voice_match",
            )
        )
        await s.commit()

    body = (
        await c.get(f"{BASE}/hearings/{hearing_id}/transcript", params={"shape": "turns"})
    ).json()
    # The hearing-level facts are present, so the leak test has something to leak.
    assert body["chaired_by"]["full_name"] == "Jonathan Dismang"
    assert body["agenda"][0]["presented_by"]["full_name"] == "Kim Hammer"

    # Not "the derived names are absent" but "no identity key exists at all" —
    # a key that exists is a key a consumer renders a placeholder for.
    removed = {
        "legislator_id",
        "legislator_name",
        "external_speaker_id",
        "speaker_display_name",
        "confidence",
        "source_method",
    }
    for row in body["segments"] + (body["turns"] or []):
        assert removed & set(row) == set()

    # The names the hearing level DOES carry must not appear anywhere below it,
    # in any value, under any key.
    rendered = json.dumps({"segments": body["segments"], "turns": body["turns"]})
    for name in ("Jonathan Dismang", "Kim Hammer", "Clarke Tucker"):
        assert name not in rendered
    for ident in (CHAIR_ID, SPONSOR_ID, SPEAKER_ID):
        assert ident not in rendered

    # The attributed segment is still served — only its speaker is gone.
    attributed = next(r for r in body["segments"] if r["idx"] == 1)
    assert attributed["text"] == "Thank you, members."
    assert attributed["start_ms"] == 1000
    assert attributed["diarization_label"] == "A"


async def test_platform_down_still_serves_the_transcript(client, hearing_id, platform_down):
    c, _ = client
    r = await c.get(f"{BASE}/hearings/{hearing_id}/transcript")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chaired_by"] is None
    # Null, not []: an outage does not get to report that this meeting had no
    # bills scheduled. Only a platform response we actually read serves a list.
    assert body["agenda"] is None
    assert body["segment_count"] == 1
    assert body["segments"][0]["text"] == "The committee will come to order"


async def test_pre_change_envelope_fields_are_untouched(client, hearing_id, platform_down):
    """Story 1.2's additive guarantee at the ENVELOPE level, asserted field by
    field: with the loader yielding nothing (today's production behaviour),
    every top-level field that existed before story 1.2 keeps its name, type
    and value, and the response gains exactly the two documented new keys and
    nothing else.

    The nested segment and turn shapes are deliberately NOT pre-change — story
    1.3 removed six identity keys from a segment and five from a turn, and the
    exact sets below are the post-suppression shapes. The envelope is the
    additive part; the speech units are the subtractive one."""
    c, _ = client
    body = (
        await c.get(f"{BASE}/hearings/{hearing_id}/transcript", params={"shape": "turns"})
    ).json()
    # transcript_provisional (2026-11-17) is the live-capture flag, false here.
    assert set(body) - _PRE_CHANGE_TRANSCRIPT_KEYS == {"chaired_by", "agenda", "transcript_provisional"}
    assert body["transcript_provisional"] is False
    assert not _PRE_CHANGE_TRANSCRIPT_KEYS - set(body)
    assert body["hearing_id"] == str(hearing_id)
    assert body["platform_scheduled_meeting_id"] == MEETING_UUID
    assert body["title"] == "Senate Revenue & Tax"
    assert body["date"] == "2026-03-30"
    assert body["ingest_status"] == "matched"
    assert body["jurisdiction"] == "AR"
    assert body["summary"] is None
    # Story 1.3 removed the six speaker-identity keys from a segment and the
    # five from a turn; D16b (2026-10-19) added the one published `speaker`.
    assert set(body["segments"][0]) == {
        "idx",
        "start_ms",
        "end_ms",
        "text",
        "diarization_label",
        "words",
        "speaker",
    }
    assert set(body["turns"][0]) == {
        "turn_index",
        "start_ms",
        "end_ms",
        "text",
        "diarization_label",
        "utterance_count",
        "speaker",
    }


async def test_hearing_list_does_not_carry_the_new_fields(client, hearing_id, platform_ok):
    """Deliberately NOT on the list endpoint — one platform fan-out per row is a
    different problem, and adding it silently would be an N+1 in production."""
    c, _ = client
    body = (await c.get(f"{BASE}/hearings")).json()
    assert body["hearings"]
    assert "chaired_by" not in body["hearings"][0]
    assert "agenda" not in body["hearings"][0]
