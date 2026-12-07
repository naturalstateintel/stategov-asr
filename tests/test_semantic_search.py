"""Semantic transcript search — guards, degrade path, and spec purity.

No real Postgres needed: the auth guards and the embed-unavailable 503 all
fire before any DB work. The pgvector query path itself is exercised
against prod data at deploy verification (and by the platform suite's
matching SQL shape).
"""

import types

from fastapi.testclient import TestClient

from legtrack_media.api import semantic
from legtrack_media.main import app
from legtrack_media.semsearch import client as semsearch_client
from legtrack_media.semsearch import spec

client = TestClient(app)


def test_embeddings_pending_rejects_without_token() -> None:
    resp = client.get("/internal/embeddings/pending")
    assert resp.status_code in (401, 503)


def test_embeddings_push_rejects_without_token() -> None:
    resp = client.post("/internal/embeddings", json={"model": "m", "items": []})
    assert resp.status_code in (401, 503)


def test_search_semantic_degrades_503_when_unconfigured(monkeypatch) -> None:
    # Unconfigured embed endpoint → EmbedUnavailableError → 503, no DB touched.
    monkeypatch.setattr(
        semsearch_client,
        "get_settings",
        lambda: types.SimpleNamespace(
            embed_endpoint_url="", embed_endpoint_token="",
            embed_model="snowflake-arctic-embed2", embed_query_timeout_s=1.0,
        ),
    )
    resp = client.get("/api/modules/media/transcripts/search-semantic?q=water")
    assert resp.status_code == 503
    assert "semantic search unavailable" in resp.json()["detail"]


def test_search_semantic_validates_query() -> None:
    resp = client.get("/api/modules/media/transcripts/search-semantic?q=a")
    assert resp.status_code == 422  # min_length=2


# The semantic hits SUBCLASS the public models, so they inherit story 1.3's
# removal — but a field added directly to a subclass would inherit nothing and
# escape the parent's exact-key locks in `test_public.py`. One shared set, used
# by both checks below, so the two can't drift apart the way two hand-written
# absent-key lists did.
SPEECH_UNIT_MUST_NOT_CARRY = {
    "legislator_id",
    "legislator_name",
    "external_speaker_id",
    "speaker_display_name",
    "speaker_confidence",
    "confidence",
    "source_method",
}


def test_semantic_hit_model_extends_search_hit() -> None:
    # The app consumes TranscriptSearchHit fields untouched + score.
    from legtrack_media.schemas import TranscriptSearchHit

    fields = set(semantic.SemanticTranscriptHit.model_fields)
    assert {"hearing_id", "segment_idx", "start_ms", "text", "score"} <= fields
    # ...and inherits story 1.3's suppression: a semantic hit is the same unit
    # of speech, so it carries no speaker identity either. Exact set, not just
    # absent keys — the subclass adds `score` and nothing else, ever.
    assert fields == set(TranscriptSearchHit.model_fields) | {"score"}
    assert not SPEECH_UNIT_MUST_NOT_CARRY & fields


def test_semantic_moment_hit_carries_no_speaker_identity() -> None:
    from legtrack_media.schemas import MomentFeedItem

    fields = set(semantic.SemanticMomentHit.model_fields)
    assert fields == set(MomentFeedItem.model_fields) | {"score"}
    assert not SPEECH_UNIT_MUST_NOT_CARRY & fields


def test_spec_prefixes_and_literal() -> None:
    assert spec.query_prefix("snowflake-arctic-embed2") == "query: "
    assert spec.document_prefix("snowflake-arctic-embed2") == ""
    assert spec.to_vector_literal([0.5, -1.25, 3.0]) == "[0.5,-1.25,3]"
    assert spec.content_sha("abc") == spec.content_sha("abc")
    assert spec.MIN_SEGMENT_CHARS == 80


def test_moments_search_semantic_degrades_503_when_unconfigured(monkeypatch) -> None:
    monkeypatch.setattr(
        semsearch_client,
        "get_settings",
        lambda: types.SimpleNamespace(
            embed_endpoint_url="", embed_endpoint_token="",
            embed_model="snowflake-arctic-embed2", embed_query_timeout_s=1.0,
        ),
    )
    resp = client.get("/api/modules/media/moments/search-semantic?q=water")
    assert resp.status_code == 503
    assert "semantic search unavailable" in resp.json()["detail"]


def test_moments_search_semantic_validates_query() -> None:
    resp = client.get("/api/modules/media/moments/search-semantic?q=a")
    assert resp.status_code == 422  # min_length=2


def test_moment_hit_model_extends_feed_item() -> None:
    # The app consumes MomentFeedItem fields untouched + score; the seg span
    # is the transcript-dedupe anchor and must stay exposed.
    fields = set(semantic.SemanticMomentHit.model_fields)
    assert {
        "hearing_id", "video_url", "start_ms", "end_ms",
        "seg_start_idx", "seg_end_idx", "framing_status", "quote", "score",
    } <= fields


def test_moment_hit_score_is_cosine_not_notability() -> None:
    # Regression: _moment_out carries intrinsic notability as `score`;
    # constructing the hit must not raise "multiple values for 'score'".
    from legtrack_media.schemas import MomentFeedItem

    base = {f: None for f in MomentFeedItem.model_fields}
    base.update(
        idx=0, start_ms=0, end_ms=1, seg_start_idx=0, seg_end_idx=1,
        title="t", kind="other", quote="q",
        score=0.9, framing_status="pending", hearing_id="00000000-0000-0000-0000-000000000000",
        jurisdiction="AR",
    )
    fields = dict(base)
    fields.pop("score")
    hit = semantic.SemanticMomentHit(**fields, score=0.42)
    assert hit.score == 0.42
