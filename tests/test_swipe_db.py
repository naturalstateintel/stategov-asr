"""DB-integration tests for swipe review: verdicts, undo, proposals, the API.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_swipe_db.py
"""
from __future__ import annotations

import os
import uuid

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

TAL = "admin@example.org"
OTHER = "helper@example.com"
LEG = uuid.UUID("11111111-1111-1111-1111-111111111111")
CHAIR = uuid.UUID("22222222-2222-2222-2222-222222222222")
ROSTER = [
    {"id": str(LEG), "full_name": "Jane Tucker", "chamber": "H", "jurisdiction": "AR"},
    {"id": str(CHAIR), "full_name": "Ricky Hill", "chamber": "S", "jurisdiction": "AR"},
]


@pytest.fixture
async def factory(monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401 - register tables on Base.metadata
    from legtrack_media.db import Base

    async def legislators(jurisdiction=None, force_refresh=False):
        return ROSTER

    async def by_id():
        return {r["id"]: r for r in ROSTER}

    monkeypatch.setattr("legtrack_media.platform.get_legislators", legislators)
    monkeypatch.setattr("legtrack_media.platform.get_legislators_by_id", by_id)
    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(eng, expire_on_commit=False)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


async def _seed(factory):
    """Label A: two auto-named (outside speaker) turns and one verified turn.
    Label B: one auto chair turn. Label C: an unnamed turn with a misheard name."""
    from legtrack_media.models import ExternalSpeaker, Hearing, TranscriptSegment

    async with factory() as s:
        h = Hearing(arkleg_hearing_id=f"t-{uuid.uuid4()}", ingest_status="matched", title="House Rules",
                    audio_url="https://arkleg-state.b-cdn.net/a.mp3")
        ext = ExternalSpeaker(display_name="Jane Doe", display_name_normalized="jane doe")
        s.add_all([h, ext])
        await s.flush()
        auto = {"kind": "speaker_v2", "method": "weak-text", "tier": "auto", "identity_key": "ext:jane doe",
                "segment_repair": {"from": 9}}
        rows = [
            dict(idx=0, diarization_label="A", text="My name is Jane Doe.", source_method="speaker_v2",
                 external_speaker_id=ext.id, evidence=auto),
            dict(idx=1, diarization_label="A", text="I support the bill.", source_method="speaker_v2",
                 external_speaker_id=ext.id, evidence={**auto, "segment_repair": None}),
            dict(idx=2, diarization_label="A", text="Thank you.", source_method="manual", legislator_id=LEG,
                 evidence={"kind": "manual"}),
            dict(idx=3, diarization_label="B", text="The committee will come to order.",
                 source_method="speaker_v2", legislator_id=CHAIR,
                 evidence={"kind": "speaker_v2", "method": "chair", "tier": "auto", "identity_key": f"leg:{CHAIR}"}),
            dict(idx=4, diarization_label="C", text="Thank you, Senator Ross.", source_method="unknown"),
        ]
        for r in rows:
            r["evidence"] = {k: v for k, v in (r.get("evidence") or {}).items() if v is not None} or None
            s.add(TranscriptSegment(hearing_id=h.id, start_ms=r["idx"] * 10_000,
                                    end_ms=r["idx"] * 10_000 + 8_000, **r))
        await s.commit()
        return h.id, ext.id


async def _segs(factory, hearing_id):
    from sqlalchemy import select

    from legtrack_media.models import TranscriptSegment

    async with factory() as s:
        rows = (await s.execute(select(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing_id)
                                .order_by(TranscriptSegment.idx))).scalars()
        return {r.idx: (r.source_method, r.legislator_id, r.external_speaker_id, r.evidence, r.text) for r in rows}


async def test_spot_check_confirm_and_reject_each_undo_to_exactly_what_was_there(factory):
    from legtrack_media import swipe

    hid, ext = await _seed(factory)
    before = await _segs(factory, hid)
    async with factory() as s:
        assert await swipe.sync_auto_spot(s, rate=1.0) == 2
        await s.commit()
        cards = await swipe.next_cards(s, "auto_spot", limit=4)
        await s.commit()
    by_name = {c["name"]: c for c in cards}
    jane, chair = by_name["Jane Doe"], by_name["Ricky Hill"]
    assert chair["role"] == "Chair" and jane["start_s"] == 0 and jane["end_s"] == 18
    assert jane["media"]["audio_url"].endswith("a.mp3") and jane["hearing"]["title"] == "House Rules"

    async with factory() as s:
        await swipe.apply_verdict(s, jane["id"], "confirm", OTHER)
        await s.commit()
    after = await _segs(factory, hid)
    assert after[0][:3] == ("manual", None, ext) and after[1][:3] == ("manual", None, ext)
    assert after[0][3]["kind"] == "swipe" and after[0][3]["by"] == OTHER
    assert after[0][3]["segment_repair"] == {"from": 9}  # repair provenance kept
    assert after[2] == before[2] and after[3] == before[3]  # verified and other turns untouched

    async with factory() as s:
        await swipe.undo_last(s, OTHER)
        await s.commit()
    assert await _segs(factory, hid) == before

    async with factory() as s:
        await swipe.apply_verdict(s, chair["id"], "reject", OTHER)
        await s.commit()
    after = await _segs(factory, hid)
    assert after[3][:3] == ("unknown", None, None)
    assert after[3][3]["kind"] == "swipe_reject" and after[3][3]["identity_key"] == f"leg:{CHAIR}"
    async with factory() as s:
        await swipe.undo_last(s, OTHER)
        await s.commit()
        with pytest.raises(swipe.VerdictError):
            await swipe.undo_last(s, OTHER)
    assert await _segs(factory, hid) == before

    async with factory() as s:  # a decided card never comes back
        await swipe.apply_verdict(s, chair["id"], "reject", OTHER)
        await s.commit()
        assert await swipe.sync_auto_spot(s, rate=1.0) == 0


async def test_v2_never_renames_a_rejected_turn(factory):
    from datetime import UTC, datetime

    from legtrack_media import swipe
    from legtrack_media.speakers.v2.live import apply_live

    hid, _ = await _seed(factory)
    async with factory() as s:
        await swipe.sync_auto_spot(s, rate=1.0)
        (chair,) = [c for c in await swipe.next_cards(s, "auto_spot") if c["role"] == "Chair"]
        await swipe.apply_verdict(s, chair["id"], "reject", OTHER)
        await s.commit()
        row = {"segment_idx": 3, "identity_key": f"leg:{CHAIR}", "display_name": "Ricky Hill",
               "legislator_id": CHAIR, "method": "chair", "score": 0.9, "tier": "auto",
               "run_at": datetime.now(UTC)}
        await apply_live(s, hid, [row])
        await s.commit()
    assert (await _segs(factory, hid))[3][0] == "unknown"


async def test_misheard_name_offers_each_candidate_then_confirm_fixes_the_text(factory):
    from sqlalchemy import select

    from legtrack_media import swipe
    from legtrack_media.models import EntityReviewQueue

    hid, _ = await _seed(factory)
    async with factory() as s:
        s.add(EntityReviewQueue(hearing_id=hid, segment_idx=4, raw_token="Senator Ross", status="pending",
                                context="Thank you, Senator Ross.", candidates=[
                                    {"text": "Senator Rice", "source": "roster_sound", "score": 0.8, "id": str(LEG)},
                                    {"text": "Senator Rose", "source": "roster_sound", "score": 0.7, "id": str(CHAIR)},
                                ]))
        await s.commit()
        assert await swipe.sync_text_decks(s) == 1
        await s.commit()
        (first,) = await swipe.next_cards(s, "misheard")
        assert first["replacement"] == "Senator Rice" and first["raw_token"] == "Senator Ross"
        await swipe.apply_verdict(s, first["id"], "reject", OTHER)
        await s.commit()
        (second,) = await swipe.next_cards(s, "misheard")
        assert second["replacement"] == "Senator Rose"
        await swipe.apply_verdict(s, second["id"], "confirm", OTHER)
        await s.commit()
        row = (await s.execute(select(EntityReviewQueue))).scalar_one()
        assert row.status == "resolved" and row.resolved_replacement == "Senator Rose"
    seg = (await _segs(factory, hid))[4]
    assert seg[4] == "Thank you, Senator Rose." and seg[0] == "unknown"

    async with factory() as s:
        await swipe.undo_last(s, OTHER)  # the confirm
        await s.commit()
        await swipe.undo_last(s, OTHER)  # the reject: the follow-on card goes too
        await s.commit()
        (again,) = await swipe.next_cards(s, "misheard")
        assert again["id"] == first["id"]
        row = (await s.execute(select(EntityReviewQueue))).scalar_one()
        assert row.status == "pending" and row.resolved_by is None
    assert (await _segs(factory, hid))[4][4] == "Thank you, Senator Ross."


async def test_reader_rename_is_owner_only_and_never_overwrites_a_verified_turn(factory):
    from sqlalchemy import select

    from legtrack_media import swipe
    from legtrack_media.models import SpeakerProposal

    hid, _ = await _seed(factory)
    async with factory() as s:
        p1 = await swipe.create_proposal(s, proposer="user_1", proposer_org=None, hearing_id=hid, segment=0,
                                         scope="speaker", name="Representative Jane Tucker", legislator_id=None)
        p2 = await swipe.create_proposal(s, proposer="user_2", proposer_org=None, hearing_id=hid, segment=0,
                                         scope="speaker", name="Jane  Tucker", legislator_id=None)
        await s.commit()
        assert p1.card_id == p2.card_id and p1.segment_idxs == [0, 1, 2]
        (card,) = await swipe.next_cards(s, "rename")
        assert card["name"] == "Jane Tucker" and card["role"] == "Representative"
        assert "2 readers" in card["evidence"] and "1 of 3 turns already verified" in card["evidence"]
        with pytest.raises(PermissionError):
            await swipe.apply_verdict(s, card["id"], "confirm", OTHER)
        await swipe.apply_verdict(s, card["id"], "confirm", TAL)
        await s.commit()
        assert {p.status for p in (await s.execute(select(SpeakerProposal))).scalars()} == {"accepted"}
    segs = await _segs(factory, hid)
    assert segs[0][:2] == ("manual", LEG) and segs[1][:2] == ("manual", LEG)
    assert segs[2][3] == {"kind": "manual"}  # the verified turn kept its own verdict

    async with factory() as s:
        await swipe.undo_last(s, TAL)
        await s.commit()
        assert {p.status for p in (await s.execute(select(SpeakerProposal))).scalars()} == {"pending"}
    assert (await _segs(factory, hid))[0][0] == "speaker_v2"


async def test_proposal_limits_and_pause(factory, monkeypatch):
    from legtrack_media import swipe

    hid, _ = await _seed(factory)
    monkeypatch.setattr(swipe, "PROPOSALS_PER_DAY", 2)
    async with factory() as s:
        for i in (0, 3):
            await swipe.create_proposal(s, proposer="u", proposer_org=None, hearing_id=hid, segment=i,
                                        scope="segment", name=f"Person {i}", legislator_id=None)
        with pytest.raises(swipe.ProposalLimit):
            await swipe.create_proposal(s, proposer="u", proposer_org=None, hearing_id=hid, segment=4,
                                        scope="segment", name="Person 4", legislator_id=None)
        await s.commit()
    monkeypatch.setattr(swipe, "PROPOSALS_PER_DAY", 50)
    async with factory() as s:
        for c in await swipe.next_cards(s, "rename"):
            await swipe.apply_verdict(s, c["id"], "reject", TAL)
        p = await swipe.create_proposal(s, proposer="u", proposer_org=None, hearing_id=hid, segment=4,
                                        scope="segment", name="Person 4", legislator_id=None)
        assert p.status == "pending"  # 2 rejections: not yet paused
        c = (await swipe.next_cards(s, "rename"))[0]
        await swipe.apply_verdict(s, c["id"], "reject", TAL)
        p = await swipe.create_proposal(s, proposer="u", proposer_org=None, hearing_id=hid, segment=1,
                                        scope="segment", name="Person 1", legislator_id=None)
        assert p.status == "paused" and p.card_id is None


async def test_api_round_trip(factory, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.auth import FirmReader, require_admin, require_firm_reader
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    hid, _ = await _seed(factory)

    async def session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = session
    app.dependency_overrides[require_admin] = lambda: TAL
    app.dependency_overrides[require_firm_reader] = lambda: FirmReader("https://clerk.example", "user_9",
                                                                        "org_aaaaaaaaaa")
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            r = await c.post("/api/modules/media/speaker-proposals",
                             json={"hearing_id": str(hid), "segments": [4], "name": "Bob Stone"})
            assert r.status_code == 201 and r.json()["status"] == "pending"
            pid = r.json()["id"]
            r = await c.post("/api/modules/media/speaker-proposals", json={"hearing_id": str(hid), "name": "X"})
            assert r.status_code == 422  # segments is required
            r = await c.get(f"/api/modules/media/speaker-proposals?hearing_id={hid}")
            assert [p["id"] for p in r.json()["proposals"]] == [pid]
            r = await c.get("/api/modules/media/admin/swipe/decks")
            decks = {d["key"]: d for d in r.json()["decks"]}
            assert decks["rename"]["pending"] == 1 and decks["rename"]["can_decide"]
            r = await c.get("/api/modules/media/admin/swipe/cards?deck=rename")
            (card,) = r.json()["cards"]
            assert card["evidence"].startswith("1 reader suggested this; new outside name")
            r = await c.post(f"/api/modules/media/admin/swipe/cards/{card['id']}/verdict", json={"verdict": "reject"})
            assert r.json()["status"] == "rejected"
            r = await c.get(f"/api/modules/media/speaker-proposals?hearing_id={hid}")
            assert r.json()["proposals"][0]["status"] == "not_accepted"
            r = await c.post("/api/modules/media/admin/swipe/undo")
            assert r.json()["card"]["id"] == card["id"]
            r = await c.delete(f"/api/modules/media/speaker-proposals/{pid}")
            assert r.status_code == 204
            r = await c.get("/api/modules/media/admin/swipe/decks")
            assert {d["key"]: d for d in r.json()["decks"]}["rename"]["pending"] == 0
    finally:
        app.dependency_overrides.clear()


async def test_a_text_card_whose_row_was_settled_elsewhere_goes_stale(factory):
    from sqlalchemy import select, update

    from legtrack_media import swipe
    from legtrack_media.models import EntityReviewQueue, ReviewCard

    hid, _ = await _seed(factory)
    async with factory() as s:
        s.add(EntityReviewQueue(hearing_id=hid, segment_idx=4, raw_token="Senator Ross", status="pending",
                                candidates=[{"text": "Senator Rice", "source": "legislator", "score": 0.8}]))
        await s.commit()
        await swipe.sync_text_decks(s)
        await s.execute(update(EntityReviewQueue).values(status="resolved", resolved_by="auto:exact-roster-v1"))
        await s.commit()
        assert await swipe.next_cards(s, "entity") == []
        await s.commit()
        assert (await s.execute(select(ReviewCard.status))).scalar_one() == "stale"
    assert (await _segs(factory, hid))[4][4] == "Thank you, Senator Ross."


async def test_one_proposal_over_several_segments_records_the_issuer(factory):
    from sqlalchemy import select

    from legtrack_media import swipe
    from legtrack_media.models import ReviewCard, SpeakerProposal

    hid, _ = await _seed(factory)
    async with factory() as s:
        p = await swipe.create_proposal(s, proposer="user_1", proposer_issuer="https://a.example",
                                        proposer_org="org_aaaaaaaaaa", hearing_id=hid, segments=[1, 0],
                                        scope="segment", name="Bob Stone", legislator_id=None)
        await s.commit()
        pid = p.id
        assert p.segment_idxs == [0, 1] and p.proposer_issuer == "https://a.example"
        card = (await s.execute(select(ReviewCard))).scalar_one()
        assert card.segment_idxs == [0, 1] and p.card_id == card.id
        with pytest.raises(ValueError):
            await swipe.create_proposal(s, proposer="user_1", proposer_org=None, hearing_id=hid, segments=[0, 99],
                                        scope="segment", name="Bob Stone", legislator_id=None)
        # The same user id under another Clerk instance is someone else.
        assert not await swipe.withdraw_proposal(s, "user_1", pid, "https://b.example")
        assert await swipe.withdraw_proposal(s, "user_1", pid, "https://a.example")
        await s.commit()
        assert (await s.execute(select(SpeakerProposal.status))).scalar_one() == "withdrawn"


async def test_a_spelling_card_covers_every_segment_and_undo_puts_all_back(factory):
    from sqlalchemy import select

    from legtrack_media import swipe
    from legtrack_media.models import EntityReviewQueue, TranscriptSegment

    hid, _ = await _seed(factory)
    async with factory() as s:
        for i in (0, 1):
            seg = (await s.execute(select(TranscriptSegment).where(
                TranscriptSegment.hearing_id == hid, TranscriptSegment.idx == i))).scalar_one()
            seg.text = "the Arkansas Towing board"
            s.add(EntityReviewQueue(hearing_id=hid, segment_idx=i, raw_token="Arkansas Towing", status="pending",
                                    context="the Arkansas Towing board",
                                    candidates=[{"text": "Arkansas Tow Board", "source": "lexicon", "score": 0.7}]))
        await s.commit()
        assert await swipe.sync_text_decks(s) == 1
        await s.commit()
        (card,) = await swipe.next_cards(s, "entity")
        assert card["segments"] == 2 and card["text"] == "the Arkansas Towing board"
        await swipe.apply_verdict(s, card["id"], "confirm", TAL)
        await s.commit()
        assert {r.status for r in (await s.execute(select(EntityReviewQueue))).scalars()} == {"resolved"}
    segs = await _segs(factory, hid)
    assert segs[0][4] == segs[1][4] == "the Arkansas Tow Board board"
    async with factory() as s:
        await swipe.undo_last(s, TAL)
        await s.commit()
    segs = await _segs(factory, hid)
    assert segs[0][4] == segs[1][4] == "the Arkansas Towing board"


async def test_autoclear_by_rule_retires_cards_and_reverts(factory):
    from sqlalchemy import select

    from legtrack_media import swipe
    from legtrack_media.models import EntityReviewQueue, ReviewCard

    hid, _ = await _seed(factory)
    async with factory() as s:
        s.add_all([
            EntityReviewQueue(hearing_id=hid, segment_idx=3, raw_token="Senator Hill", status="pending",
                              context="Thank you Senator Hill", candidates=[
                                  {"text": "Senator Ricky Hill", "source": "legislator", "score": 0.8}]),
            EntityReviewQueue(hearing_id=hid, segment_idx=4, raw_token="Senator Ross", status="pending",
                              context="Thank you, Senator Ross.", candidates=[
                                  {"text": "Senator Rice", "source": "legislator", "score": 0.8}]),
        ])
        await s.commit()
        await swipe.sync_text_decks(s)
        await s.commit()
        dry = await swipe.autoclear_entity(s, rule="exact-roster-v1")
        assert dry["would_clear"] == 1 and dry["sample"][0]["token"] == "Senator Hill"
        out = await swipe.autoclear_entity(s, apply=True, rule="exact-roster-v1")
        await s.commit()
        assert out["cleared"] == 1 and out["cards_retired"] == 1
        assert (await swipe.deck_counts(s))["entity"]["pending"] == 1
        back = await swipe.revert_autoclear(s, "exact-roster-v1")
        await s.commit()
        assert back == {"rule": "exact-roster-v1", "rows_reopened": 1, "cards_restored": 1}
        assert {r.status for r in (await s.execute(select(EntityReviewQueue))).scalars()} == {"pending"}
        assert {c.status for c in (await s.execute(select(ReviewCard))).scalars()} == {"pending"}


async def test_a_retranscribed_line_makes_its_rename_card_and_proposal_stale(factory):
    from sqlalchemy import select, update

    from legtrack_media import swipe
    from legtrack_media.models import ReviewCard, SpeakerProposal, TranscriptSegment

    hid, _ = await _seed(factory)
    async with factory() as s:
        p = await swipe.create_proposal(s, proposer="user_1", proposer_org=None, hearing_id=hid, segment=4,
                                        scope="segment", name="Bob Stone", legislator_id=None)
        await s.commit()
        pid, cid = p.id, p.card_id
        assert set(p.segment_prints) == {"4"}
        assert (await s.get(ReviewCard, cid)).meta["prints"] == p.segment_prints
        # A spelling fix keeps the words as heard in raw_text: same line, card stays.
        await s.execute(update(TranscriptSegment).where(TranscriptSegment.hearing_id == hid,
                                                        TranscriptSegment.idx == 4).values(
            text="Thank you, Senator Rice.",
            text_corrections={"status": "corrected", "raw_text": "Thank you, Senator Ross."}))
        await s.commit()
        assert [c["id"] for c in await swipe.next_cards(s, "rename")] == [cid]
        # A re-transcription rewrites idx 4 in place with a different line.
        await s.execute(update(TranscriptSegment).where(TranscriptSegment.hearing_id == hid,
                                                        TranscriptSegment.idx == 4).values(
            text="We are adjourned.", text_corrections=None))
        await s.commit()
        with pytest.raises(swipe.VerdictError):
            await swipe.apply_verdict(s, cid, "confirm", TAL)
        await s.commit()
        assert (await s.get(ReviewCard, cid)).status == "stale"
        assert (await s.get(SpeakerProposal, pid)).status == "stale"
        assert (await _segs(factory, hid))[4][:3] == ("unknown", None, None)  # never applied
        # The same index proposed again is a new line, so it gets a new card.
        p2 = await swipe.create_proposal(s, proposer="user_1", proposer_org=None, hearing_id=hid, segment=4,
                                         scope="segment", name="Bob Stone", legislator_id=None)
        await s.commit()
        assert p2.status == "pending" and p2.card_id != cid
        assert [c["id"] for c in await swipe.next_cards(s, "rename")] == [p2.card_id]
        assert (await s.execute(select(ReviewCard.status).where(ReviewCard.id == cid))).scalar_one() == "stale"


async def test_a_rename_card_found_stale_on_deck_load_takes_its_proposals_with_it(factory):
    from sqlalchemy import update

    from legtrack_media import swipe
    from legtrack_media.models import SpeakerProposal, TranscriptSegment

    hid, _ = await _seed(factory)
    async with factory() as s:
        p = await swipe.create_proposal(s, proposer="user_1", proposer_org=None, hearing_id=hid, segment=3,
                                        scope="segment", name="Bob Stone", legislator_id=None)
        await s.commit()
        await s.execute(update(TranscriptSegment).where(TranscriptSegment.hearing_id == hid,
                                                        TranscriptSegment.idx == 3).values(start_ms=31_000))
        await s.commit()
        assert await swipe.next_cards(s, "rename") == []
        await s.commit()
        assert (await s.get(SpeakerProposal, p.id)).status == "stale"
