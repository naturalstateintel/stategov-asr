"""Story 1.3 trust surface, as amended by D16b (2026-10-19): a served UNIT OF
SPEECH carries speaker identity only where the name clears the publish bar.

Attribution in this module is mostly inferred from voice. D16 retired turn-level
speaker labels; Tal amended it on 2026-10-19 once speaker ID v2's auto tier
measured 0.11% wrong. Search hits and moments still carry no identity at all.
A transcript segment or turn carries exactly one identity field, `speaker`,
which is null unless a person confirmed the name (verified) or speaker ID v2
named it at the auto tier (not verified). No legislator id or name, external
speaker id, attribution confidence or source method appears at the top level.
A v1 voice match and a manual label from the 2026-06-02 cluster_bulk pass stay
unnamed.

The guarantee is scoped to units of speech, not to the whole API surface.
`GET /external-speakers` still serves `external_speaker_id` plus real witness
names, and is excluded deliberately: it is a flat directory that maps nobody to
a hearing, a segment or a turn, so it cannot put a name back on a transcript.
(`GET /hearings/{id}/chapters` likewise still serves a `confidence`, which is a
chapter-boundary score and not a speaker claim.) Story 1.2's hearing-level
`chaired_by` / `agenda[].presented_by` are facts about the RECORD and are also
out of this guarantee — which is why the raw-text scans below are scoped to the
speech-unit collections rather than the whole envelope.

The counterpart assertion lives here too: `/admin/hearings/{id}/review` still
serves all six. The admin review queue is what PRODUCES and corrects the
retained attribution, so gutting it would make the retained data unmaintainable
within a season. These two halves are the split's only proof.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_public_no_speaker_identity.py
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

PUBLIC = "/api/modules/media"
ADMIN = "/api/modules/media/admin"

# The platform legislator the voice pipeline attributed segment 0 to, and the
# media-local external speaker it attributed segment 2 to. Both must vanish from
# every public payload and survive on /admin.
LEGISLATOR_ID = "77777777-7777-7777-7777-777777777777"
LEGISLATOR_NAME = "Clarke Tucker"
EXTERNAL_NAME = "Steve Unger"
# A SECOND legislator, attributed to the second seeded moment. It exists so the
# "?legislator_id= no longer filters" test can actually fail: with one moment in
# the feed, a restored filter keyed on LEGISLATOR_ID would still return it and
# the assertion would hold.
OTHER_LEGISLATOR_ID = "88888888-8888-8888-8888-888888888888"
# The legislator speaker ID v2 named at the auto tier (segment 3). Public.
AUTO_LEGISLATOR_ID = "99999999-9999-9999-9999-999999999999"
AUTO_LEGISLATOR_NAME = "Jamie Scott"
PUBLIC_SEGMENT_KEYS = {"idx", "start_ms", "end_ms", "text", "diarization_label", "words", "speaker"}
PUBLIC_TURN_KEYS = {"turn_index", "start_ms", "end_ms", "text", "diarization_label", "utterance_count", "speaker"}
# Per segment idx: what the public may see. 0 = v1 voice match, 1 = unknown,
# 2 = a person's label, 3 = v2 auto tier, 4 = a cluster_bulk manual label.
EXPECTED_SPEAKERS = [
    None,
    None,
    {"name": EXTERNAL_NAME, "legislator_id": None, "verified": True, "verification_source": "human"},
    {"name": AUTO_LEGISLATOR_NAME, "legislator_id": AUTO_LEGISLATOR_ID, "verified": False, "verification_source": None},
    None,
]

# Every key story 1.3 removed. Asserted as an ABSENT-key set, not as null values.
REMOVED_SEGMENT_KEYS = {
    "legislator_id",
    "legislator_name",
    "external_speaker_id",
    "speaker_display_name",
    "confidence",
    "source_method",
}
REMOVED_MOMENT_KEYS = {
    "legislator_id",
    "legislator_name",
    "external_speaker_id",
    "speaker_display_name",
    "speaker_confidence",
    "source_method",
}
# Raw-text scan set. `confidence` is NOT in this set — as a bare substring it
# would match legitimate non-attribution fields that survive by design: a
# segment's per-word ASR `confidence`, a moment's `framing_confidence`, and the
# chapter-boundary `confidence` on ChapterOut. Attribution confidence is caught
# instead by the exact-key-set assertions below (and by `speaker_confidence`,
# which is only ever an attribution claim).
FORBIDDEN_SUBSTRINGS = (
    "legislator_id",
    "legislator_name",
    "external_speaker_id",
    "speaker_display_name",
    "speaker_confidence",
    "source_method",
)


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


@pytest.fixture(autouse=True)
def platform_resolves_names(monkeypatch):
    """The platform DOES know this legislator's name. Without this the test
    would pass trivially — a name that could never be resolved is not a name
    that could ever leak."""
    import legtrack_media.platform as platform

    async def legislators(jurisdiction=None, force_refresh=False):
        return [
            {
                "id": LEGISLATOR_ID,
                "arkleg_member_id": "3001",
                "full_name": LEGISLATOR_NAME,
            },
            {
                "id": AUTO_LEGISLATOR_ID,
                "arkleg_member_id": "3002",
                "full_name": AUTO_LEGISLATOR_NAME,
            },
        ]

    async def nothing(*args, **kwargs):
        raise RuntimeError("not needed by this test")

    monkeypatch.setattr(platform, "get_legislators", legislators)
    monkeypatch.setattr(platform, "get_committee_members", nothing)
    monkeypatch.setattr(platform, "get_hearing_detail", nothing)
    monkeypatch.setattr(platform, "get_bill", nothing)


@pytest.fixture
async def seeded(client):
    """One hearing whose segments carry BOTH kinds of attribution: a platform
    legislator and a media-local external speaker. Segment 1 is a third,
    unattributed voice sharing a diarization label with segment 0 so the
    grouping keys have something to disagree about."""
    from legtrack_media.models import (
        ExternalSpeaker,
        Hearing,
        HearingMoment,
        SpeakerConfirmation,
        TranscriptSegment,
    )

    _c, factory = client
    async with factory() as s:
        ext = ExternalSpeaker(
            display_name=EXTERNAL_NAME,
            display_name_normalized=EXTERNAL_NAME.lower(),
            kind="witness",
        )
        s.add(ext)
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            title="Senate Revenue & Tax",
            ingest_status="matched",
            jurisdiction="AR",
            date=date(2026, 3, 30),
            video_url="https://cdn.example/h.mp4",
            duration_ms=3_600_000,
        )
        s.add(h)
        await s.flush()
        s.add_all(
            [
                TranscriptSegment(
                    hearing_id=h.id,
                    idx=0,
                    start_ms=0,
                    end_ms=1_000,
                    text="The budget request is before the committee",
                    diarization_label="A",
                    legislator_id=uuid.UUID(LEGISLATOR_ID),
                    confidence=0.91,
                    source_method="voice_match",
                    words=[
                        {
                            "text": "The",
                            "start_ms": 0,
                            "end_ms": 100,
                            "confidence": 0.99,
                        }
                    ],
                ),
                TranscriptSegment(
                    hearing_id=h.id,
                    idx=1,
                    start_ms=1_000,
                    end_ms=2_000,
                    text="Thank you, members.",
                    diarization_label="A",
                    source_method="unknown",
                ),
                TranscriptSegment(
                    hearing_id=h.id,
                    idx=2,
                    start_ms=2_000,
                    end_ms=3_000,
                    text="I speak in support of the budget line",
                    diarization_label="B",
                    external_speaker_id=ext.id,
                    confidence=0.88,
                    source_method="manual",
                ),
                TranscriptSegment(
                    hearing_id=h.id,
                    idx=3,
                    start_ms=3_000,
                    end_ms=4_000,
                    text="Members, the motion carries.",
                    diarization_label="C",
                    legislator_id=uuid.UUID(AUTO_LEGISLATOR_ID),
                    confidence=0.82,
                    source_method="speaker_v2",
                ),
                TranscriptSegment(
                    hearing_id=h.id,
                    idx=4,
                    start_ms=4_000,
                    end_ms=5_000,
                    text="We will take that up next week.",
                    diarization_label="D",
                    legislator_id=uuid.UUID(LEGISLATOR_ID),
                    confidence=0.9,
                    source_method="manual",
                ),
            ]
        )
        s.add(
            SpeakerConfirmation(
                hearing_id=h.id,
                diarization_label="D",
                action="approve",
                legislator_id=uuid.UUID(LEGISLATOR_ID),
                acted_by="bulk@example.test",
                detail={"source": "cluster_bulk"},
            )
        )
        s.add_all(
            [
                HearingMoment(
                    hearing_id=h.id,
                    idx=0,
                    start_ms=0,
                    end_ms=45_000,
                    seg_start_idx=0,
                    seg_end_idx=0,
                    title="Budget request laid before the committee",
                    kind="bill_discussion",
                    quote="The budget request is before the committee",
                    legislator_id=uuid.UUID(LEGISLATOR_ID),
                    speaker_confidence=0.93,
                    source_method="voice_match",
                    score=0.9,
                ),
                # Attributed to a DIFFERENT legislator on purpose: two moments
                # with two speakers is what makes a restored `?legislator_id=`
                # filter observable as a shrunken feed.
                HearingMoment(
                    hearing_id=h.id,
                    idx=1,
                    start_ms=2_000,
                    end_ms=47_000,
                    seg_start_idx=2,
                    seg_end_idx=2,
                    title="Witness speaks in support",
                    kind="testimony",
                    quote="I speak in support of the budget line",
                    legislator_id=uuid.UUID(OTHER_LEGISLATOR_ID),
                    speaker_confidence=0.71,
                    source_method="manual",
                    score=0.5,
                ),
            ]
        )
        await s.commit()
        return h.id, ext.id


def _assert_clean(*collections: list | None) -> None:
    """No removed key name, and no resolvable identity, anywhere in the raw
    serialized JSON of the SPEECH-UNIT collections handed in — not under a
    renamed key, not nested, not in a value.

    Scoped to segments / turns / search hits / moments deliberately, the way
    `test_hearing_attribution_db.py` scopes its scan. The transcript envelope
    also carries story 1.2's hearing-level `chaired_by` / `agenda[].presented_by`,
    whose `HearingRoleHolderOut` legitimately HAS a `legislator_id` field and a
    real name. Scanning the whole envelope only passes today because this
    fixture leaves both null; a future fixture that resolves a chair would turn
    it red for a non-leak. The scan stays just as strict over what it covers.
    """
    raw = json.dumps([c for c in collections if c is not None])
    for token in FORBIDDEN_SUBSTRINGS:
        assert token not in raw, f"{token!r} leaked into a public payload"
    assert LEGISLATOR_ID not in raw
    assert OTHER_LEGISLATOR_ID not in raw
    assert LEGISLATOR_NAME not in raw
    assert EXTERNAL_NAME not in raw


def _unnamed_view(units: list[dict]) -> list[dict]:
    """The units without their `speaker`, whose content is asserted exactly."""
    return [{k: v for k, v in u.items() if k != "speaker"} for u in units]


async def test_public_segments_carry_only_published_speakers(client, seeded):
    c, _ = client
    hid, _ext_id = seeded
    r = await c.get(f"{PUBLIC}/hearings/{hid}/transcript")
    assert r.status_code == 200, r.text
    body = r.json()

    for seg in body["segments"]:
        assert set(seg) == PUBLIC_SEGMENT_KEYS
    # A person's label and a v2 auto-tier name are served; a v1 voice match,
    # an unknown and a cluster_bulk manual label are not.
    assert [s["speaker"] for s in body["segments"]] == EXPECTED_SPEAKERS
    # Text, timings, labels and per-word ASR confidence all survive untouched.
    assert [s["text"] for s in body["segments"]] == [
        "The budget request is before the committee",
        "Thank you, members.",
        "I speak in support of the budget line",
        "Members, the motion carries.",
        "We will take that up next week.",
    ]
    assert [s["diarization_label"] for s in body["segments"]] == ["A", "A", "B", "C", "D"]
    assert body["segments"][0]["words"][0]["confidence"] == 0.99
    _assert_clean(_unnamed_view(body["segments"]))
    # The voice-matched / bulk-labelled legislator is nowhere, speaker included.
    raw = json.dumps(body["segments"])
    assert LEGISLATOR_ID not in raw and LEGISLATOR_NAME not in raw
    # `words` is the one unmodelled hole in the locked shape: `list[dict]`,
    # served verbatim from whatever ingest wrote. AssemblyAI DOES return a
    # per-word `speaker`, and `transcription._utterance_words` dropping it is
    # the only thing keeping it out of this payload — a key-set assertion on
    # the segment cannot see one level down. Lock the word entry too.
    for seg in body["segments"]:
        for w in seg["words"] or []:
            assert set(w) <= {"text", "start_ms", "end_ms", "confidence"}, sorted(w)


async def test_public_turns_carry_only_published_speakers(client, seeded):
    c, _ = client
    hid, _ext_id = seeded
    r = await c.get(f"{PUBLIC}/hearings/{hid}/transcript", params={"shape": "turns"})
    assert r.status_code == 200, r.text
    turns = r.json()["turns"]

    for turn in turns:
        assert set(turn) == PUBLIC_TURN_KEYS
    # Grouping is UNCHANGED: segments 0 and 1 share diarization label "A" but
    # differ on legislator_id, so they are still separate turns.
    assert len(turns) == 5
    assert [t["utterance_count"] for t in turns] == [1, 1, 1, 1, 1]
    assert [t["diarization_label"] for t in turns] == ["A", "A", "B", "C", "D"]
    assert [t["speaker"] for t in turns] == EXPECTED_SPEAKERS
    _assert_clean(_unnamed_view(turns))
    raw = json.dumps(turns)
    assert LEGISLATOR_ID not in raw and LEGISLATOR_NAME not in raw


async def test_search_hits_carry_no_speaker_identity(client, seeded):
    c, _ = client
    r = await c.get(f"{PUBLIC}/transcripts/search", params={"q": "budget"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total"] == 2
    assert body["query"] == "budget"

    for hit in body["hits"]:
        assert set(hit) == {
            "hearing_id",
            "platform_scheduled_meeting_id",
            "hearing_title",
            "hearing_date",
            "arkleg_hearing_id",
            "sliq_content_id",
            "segment_idx",
            "start_ms",
            "end_ms",
            "text",
            "jurisdiction",
        }
    assert {h["segment_idx"] for h in body["hits"]} == {0, 2}
    _assert_clean(body["hits"])


async def test_search_by_legislator_is_gone(client, seeded):
    """Not narrowed to id-only, not moved to a header — gone. `q` is required
    now, so a caller passing only the old param gets a validation error rather
    than that legislator's quotes."""
    c, _ = client
    r = await c.get(f"{PUBLIC}/transcripts/search", params={"legislator_id": LEGISLATOR_ID})
    assert r.status_code == 422
    assert any(e["loc"][-1] == "q" for e in r.json()["detail"])


async def test_moments_carry_no_speaker_identity(client, seeded):
    c, _ = client
    hid, _ext_id = seeded

    per_hearing = await c.get(f"{PUBLIC}/hearings/{hid}/moments")
    assert per_hearing.status_code == 200, per_hearing.text
    moments = per_hearing.json()["moments"]
    moment = next(m for m in moments if m["idx"] == 0)

    # Exact key set, not just "the six are absent" — an absent-key check would
    # pass a future identity field arriving under a NEW name.
    for m in moments:
        assert set(m) == {
            "idx",
            "start_ms",
            "end_ms",
            "seg_start_idx",
            "seg_end_idx",
            "title",
            "kind",
            "bill",
            "disposition",
            "quote",
            "score",
            "model",
            "generated_at",
            "framing_status",
            "crop_center_x",
            "framing_confidence",
            # A still of the moment (keyframes.py); a URL, never identity.
            "thumbnail_url",
        }
    assert not REMOVED_MOMENT_KEYS & set(moment)
    # Everything a clip actually needs is untouched.
    assert moment["quote"] == "The budget request is before the committee"
    assert (moment["seg_start_idx"], moment["seg_end_idx"]) == (0, 0)
    assert moment["framing_status"] == "pending"
    assert moment["score"] == 0.9
    _assert_clean(moments)

    feed = await c.get(f"{PUBLIC}/moments")
    assert feed.status_code == 200, feed.text
    feed_moments = feed.json()["moments"]
    for m in feed_moments:
        assert not REMOVED_MOMENT_KEYS & set(m)
    _assert_clean(feed_moments)


async def test_moments_legislator_filter_is_gone(client, seeded):
    """The param no longer exists, so it is ignored: the full feed comes back
    rather than a speaker-filtered slice."""
    c, _ = client
    unfiltered = (await c.get(f"{PUBLIC}/moments")).json()
    # Two moments, two DIFFERENT speakers. A restored filter would return one.
    assert unfiltered["total"] == 2
    filtered = await c.get(f"{PUBLIC}/moments", params={"legislator_id": LEGISLATOR_ID})
    assert filtered.status_code == 200, filtered.text
    assert filtered.json()["total"] == unfiltered["total"] == 2
    assert {m["idx"] for m in filtered.json()["moments"]} == {0, 1}
    _assert_clean(filtered.json()["moments"])


async def test_admin_review_still_carries_full_identity(client, seeded):
    """The other half of the split. /admin is the correction workflow that
    produces the retained attribution; if this ever goes quiet, the retained
    data stops being maintainable and the epic's own exception is void."""
    c, _ = client
    hid, ext_id = seeded
    r = await c.get(f"{ADMIN}/hearings/{hid}/review")
    assert r.status_code == 200, r.text
    segs = {s["idx"]: s for s in r.json()["segments"]}

    for seg in segs.values():
        assert set(seg) >= REMOVED_SEGMENT_KEYS

    assert segs[0]["legislator_id"] == LEGISLATOR_ID
    assert segs[0]["legislator_name"] == LEGISLATOR_NAME
    assert segs[0]["speaker_display_name"] == LEGISLATOR_NAME
    assert segs[0]["confidence"] == 0.91
    assert segs[0]["source_method"] == "voice_match"

    assert segs[2]["external_speaker_id"] == str(ext_id)
    assert segs[2]["speaker_display_name"] == EXTERNAL_NAME
    assert segs[2]["source_method"] == "manual"


async def test_public_and_admin_models_are_independent(client):
    """A full copy, not a subclass: neither surface may gain or lose a field by
    inheriting from the other, which is the whole point of the split."""
    from legtrack_media.schemas import AdminTranscriptSegmentOut, TranscriptSegmentOut

    assert not issubclass(AdminTranscriptSegmentOut, TranscriptSegmentOut)
    assert not issubclass(TranscriptSegmentOut, AdminTranscriptSegmentOut)
    assert not REMOVED_SEGMENT_KEYS & set(TranscriptSegmentOut.model_fields)
    assert set(TranscriptSegmentOut.model_fields) == PUBLIC_SEGMENT_KEYS
    assert set(AdminTranscriptSegmentOut.model_fields) >= REMOVED_SEGMENT_KEYS
