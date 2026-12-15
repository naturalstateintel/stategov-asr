"""Public transcript endpoints — validation-layer smoke tests.

These hit FastAPI's request validation, which fires before the handler
touches Postgres, so they run without a DB. Confirms the endpoints are
wired (not 501 stubs) and enforce their query contracts.
"""

from fastapi.testclient import TestClient

from legtrack_media.main import app

client = TestClient(app)


def test_transcript_rejects_bad_uuid() -> None:
    # Bad path param → 422 from FastAPI before any DB work. Proves the
    # route exists and is no longer a 501 stub.
    resp = client.get("/api/modules/media/hearings/not-a-uuid/transcript")
    assert resp.status_code == 422


def test_search_requires_query() -> None:
    # `q` is the ONLY way to filter now — search by legislator was removed (D16),
    # so a bare call is a FastAPI missing-required-param 422, not a handler guard.
    resp = client.get("/api/modules/media/transcripts/search")
    assert resp.status_code == 422
    missing = [e for e in resp.json()["detail"] if e["type"] == "missing"]
    assert [e["loc"][-1] for e in missing] == ["q"]


def test_search_rejects_too_short_query() -> None:
    resp = client.get("/api/modules/media/transcripts/search", params={"q": "a"})
    assert resp.status_code == 422


def test_search_by_legislator_alone_is_gone() -> None:
    # The old `legislator_id` param is not a narrowed filter, it is gone. An
    # unknown query param is ignored, so a caller passing only legislator_id
    # now trips the missing-`q` 422 rather than fetching a legislator's quotes.
    resp = client.get(
        "/api/modules/media/transcripts/search",
        params={"legislator_id": "8b2c1e5e-0000-4000-8000-000000000001"},
    )
    assert resp.status_code == 422
    assert any(e["loc"][-1] == "q" for e in resp.json()["detail"])


def test_hearings_list_rejects_bad_limit() -> None:
    resp = client.get("/api/modules/media/hearings", params={"limit": 9999})
    assert resp.status_code == 422


def test_witnesses_rejects_bad_uuid() -> None:
    # Bad path param → 422 before any DB work. Proves the route is wired.
    resp = client.get("/api/modules/media/hearings/not-a-uuid/witnesses")
    assert resp.status_code == 422


def test_external_speakers_rejects_short_query() -> None:
    resp = client.get("/api/modules/media/external-speakers", params={"q": "a"})
    assert resp.status_code == 422


def test_external_speakers_rejects_bad_limit() -> None:
    resp = client.get("/api/modules/media/external-speakers", params={"limit": 9999})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Story 1.3 shape locks — NO database required.
#
# The endpoint-level trust surface (tests/test_public_no_speaker_identity.py)
# is gated on MEDIA_TEST_DATABASE_URL and this repo has no CI, so on a default
# run nothing pins the public shapes at all. These assert the response MODELS
# directly: no Postgres, no fixtures, and they fail the moment a speaker field
# is re-added to a public model or dropped from the admin one.
# ---------------------------------------------------------------------------

PUBLIC_SPEECH_UNIT_MODELS_MUST_NOT_CARRY = {
    "legislator_id",
    "legislator_name",
    "external_speaker_id",
    "speaker_display_name",
    "speaker_confidence",
    "confidence",
    "source_method",
}


def test_transcript_segment_out_field_set_is_locked() -> None:
    from legtrack_media.schemas import TranscriptSegmentOut

    assert set(TranscriptSegmentOut.model_fields) == {
        "idx",
        "start_ms",
        "end_ms",
        "text",
        "diarization_label",
        "words",
        "speaker",
    }


def test_published_speaker_out_field_set_is_locked() -> None:
    # D16b (2026-10-19): the only identity a public segment or turn may carry.
    # Only the verification category is public. Keep raw methods and scores private.
    from legtrack_media.schemas import PublishedSpeakerOut

    assert set(PublishedSpeakerOut.model_fields) == {"name", "legislator_id", "verified", "verification_source"}


def test_transcript_turn_out_field_set_is_locked() -> None:
    from legtrack_media.schemas import TranscriptTurnOut

    assert set(TranscriptTurnOut.model_fields) == {
        "turn_index",
        "start_ms",
        "end_ms",
        "text",
        "diarization_label",
        "utterance_count",
        "speaker",
    }


def test_transcript_search_hit_field_set_is_locked() -> None:
    from legtrack_media.schemas import TranscriptSearchHit

    assert set(TranscriptSearchHit.model_fields) == {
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


def test_moment_out_field_set_is_locked() -> None:
    from legtrack_media.schemas import MomentOut

    assert set(MomentOut.model_fields) == {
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
        # A still of the moment (keyframes.py); a URL, never speaker identity.
        "thumbnail_url",
    }


def test_no_public_speech_unit_model_carries_speaker_identity() -> None:
    # One assertion over all four, so a field added under a name none of the
    # exact sets above anticipated still trips something.
    from legtrack_media.schemas import (
        MomentOut,
        TranscriptSearchHit,
        TranscriptSegmentOut,
        TranscriptTurnOut,
    )

    for model in (TranscriptSegmentOut, TranscriptTurnOut, TranscriptSearchHit, MomentOut):
        leaked = PUBLIC_SPEECH_UNIT_MODELS_MUST_NOT_CARRY & set(model.model_fields)
        assert leaked == set(), f"{model.__name__} carries {sorted(leaked)}"


def test_admin_transcript_segment_out_field_set_is_locked() -> None:
    # The other half of the full-copy-not-subclass bargain: nothing else stops
    # the admin shape quietly LOSING a field (`words`, `diarization_label`, or
    # any of the six), which would break the correction workflow the retained
    # attribution depends on.
    from legtrack_media.schemas import AdminTranscriptSegmentOut

    assert set(AdminTranscriptSegmentOut.model_fields) == {
        "idx",
        "start_ms",
        "end_ms",
        "text",
        "diarization_label",
        "legislator_id",
        "legislator_name",
        "external_speaker_id",
        "speaker_display_name",
        "confidence",
        "source_method",
        "words",
    }


def test_public_and_admin_segment_models_are_independent() -> None:
    from legtrack_media.schemas import AdminTranscriptSegmentOut, TranscriptSegmentOut

    assert not issubclass(AdminTranscriptSegmentOut, TranscriptSegmentOut)
    assert not issubclass(TranscriptSegmentOut, AdminTranscriptSegmentOut)


# The speech-unit response schemas reachable from the public transcript, search
# and moment paths. Named explicitly rather than crawled: crawling would also
# pull in `HearingRoleHolderOut` (story 1.2's chair/sponsor, which legitimately
# HAS a `legislator_id` — a fact about the record, not a claim about a voice)
# and `ChapterOut` (boundary `confidence`), and an exclusion list that grows
# silently is how a real leak gets excluded by accident.
_PUBLIC_SPEECH_UNIT_SCHEMAS = (
    "TranscriptSegmentOut",
    "TranscriptTurnOut",
    "TranscriptSearchHit",
    "MomentOut",
    "MomentFeedItem",
    "SemanticTranscriptHit",
    "SemanticMomentHit",
)


def test_openapi_documents_no_removed_field_or_query_param() -> None:
    """The story's fourth acceptance criterion, automated.

    It was a manual verification step, which on a repo with no CI means it ran
    once. It needs no database, so it can guard the default run — the only gate
    this repo actually has.
    """
    from legtrack_media.main import app

    schema = app.openapi()
    components = schema["components"]["schemas"]

    for name in _PUBLIC_SPEECH_UNIT_SCHEMAS:
        assert name in components, f"{name} vanished from the OpenAPI schema"
        leaked = PUBLIC_SPEECH_UNIT_MODELS_MUST_NOT_CARRY & set(
            components[name].get("properties", {})
        )
        assert leaked == set(), f"{name} documents {sorted(leaked)}"

    # No public (non-/admin, non-/internal) operation documents a speaker filter.
    for path, ops in schema["paths"].items():
        if "/admin/" in path or path.startswith("/internal/"):
            continue
        for method, op in ops.items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            params = {p["name"] for p in op.get("parameters", [])}
            leaked = params & {"legislator_id", "external_speaker_id"}
            assert leaked == set(), f"{method.upper()} {path} documents {sorted(leaked)}"


def test_openapi_admin_review_still_documents_full_identity() -> None:
    # The other side of the split: the correction workflow's contract must not
    # quietly lose the identity it exists to maintain.
    from legtrack_media.main import app

    props = set(
        app.openapi()["components"]["schemas"]["AdminTranscriptSegmentOut"]["properties"]
    )
    assert {
        "legislator_id",
        "legislator_name",
        "external_speaker_id",
        "speaker_display_name",
        "confidence",
        "source_method",
    } <= props


def test_speaker_namer_publishes_only_verified_and_auto_tier_names() -> None:
    import uuid

    from legtrack_media.speakers.published import SpeakerNamer

    leg, ext = uuid.uuid4(), uuid.uuid4()
    name = SpeakerNamer({"BULK"}, {leg: "Jamie Scott"}, {ext: "Steve Unger"})
    assert name(leg, None, "speaker_v2", "A").model_dump() == {
        "name": "Jamie Scott", "legislator_id": leg, "verified": False, "verification_source": None}
    assert name(None, ext, "manual", "B").model_dump() == {
        "name": "Steve Unger", "legislator_id": None, "verified": True, "verification_source": "human"}
    # A cluster_bulk label, a v1 voice match or evidence name, and a name the
    # platform could not resolve all stay unnamed.
    assert name(leg, None, "manual", "BULK") is None
    assert name(leg, None, "voice_match", "A") is None
    assert name(leg, None, "evidence", "A") is None
    assert name(uuid.uuid4(), None, "speaker_v2", "A") is None
    assert name(None, None, "manual", "A") is None
