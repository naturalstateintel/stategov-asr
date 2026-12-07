"""Worker enqueue logic — pure-function tests for the row builder + top_matches."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

from legtrack_media.speakers.profiles import top_matches
from legtrack_media.worker import _build_review_row


def test_top_matches_returns_descending_by_similarity() -> None:
    query = [1.0, 0.0]
    profiles = [
        (uuid.uuid4(), [0.5, 0.5]),
        (uuid.uuid4(), [1.0, 0.0]),
        (uuid.uuid4(), [-1.0, 0.0]),
    ]
    matches = top_matches(query, profiles, n=3)
    assert len(matches) == 3
    assert matches[0].similarity > matches[1].similarity > matches[2].similarity
    assert matches[0].similarity == 1.0  # exact match
    assert matches[2].similarity == -1.0  # opposite vector


def test_top_matches_caps_at_n() -> None:
    query = [1.0, 0.0]
    profiles = [(uuid.uuid4(), [1.0, 0.0]) for _ in range(10)]
    matches = top_matches(query, profiles, n=3)
    assert len(matches) == 3


def test_top_matches_empty_inputs() -> None:
    assert top_matches([], [], n=3) == []
    assert top_matches([1.0], [], n=3) == []
    assert top_matches([], [(uuid.uuid4(), [1.0])], n=3) == []


def test_build_review_row_basic() -> None:
    hearing = SimpleNamespace(
        id=uuid.uuid4(),
        audio_url="https://arkleg-state.b-cdn.net/abc.mp3",
    )
    leg_a, leg_b = uuid.uuid4(), uuid.uuid4()
    segments = [
        SimpleNamespace(idx=2, start_ms=20000, end_ms=23000, text="second"),
        SimpleNamespace(idx=0, start_ms=10000, end_ms=12000, text="first"),
        SimpleNamespace(idx=1, start_ms=15000, end_ms=18000, text="middle"),
    ]
    profiles = [(leg_a, [1.0, 0.0]), (leg_b, [0.0, 1.0])]
    embeddings = [[1.0, 0.0], [0.9, 0.1], [0.95, 0.05]]
    row = _build_review_row(
        hearing, "SPEAKER_A", segments, [1.0, 0.0], embeddings, profiles
    )

    assert row["hearing_id"] == hearing.id
    assert row["diarization_label"] == "SPEAKER_A"
    assert row["status"] == "pending"
    assert row["clip_url"] == hearing.audio_url
    assert row["clip_start_ms"] == 10000
    assert row["clip_end_ms"] == 23000
    assert row["utterance_count"] == 3
    assert row["total_duration_ms"] == 2000 + 3000 + 3000
    assert row["transcript_excerpt"].startswith("first middle second")
    assert len(row["candidates"]) == 2
    # Worker writes voice_profile_id (alembic 0006 polymorphic shape).
    # The `Match.legislator_id` field is named historically; after the
    # migration it carries voice_profile_id.
    assert row["candidates"][0]["voice_profile_id"] == str(leg_a)
    assert row["candidates"][0]["similarity"] > row["candidates"][1]["similarity"]
    assert row["embeddings"] == embeddings


def test_build_review_row_no_segments() -> None:
    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url=None)
    row = _build_review_row(hearing, "SPEAKER_X", [], [1.0], [], [])
    assert row["clip_start_ms"] is None
    assert row["clip_end_ms"] is None
    assert row["utterance_count"] == 0
    assert row["total_duration_ms"] is None
    assert row["transcript_excerpt"] is None
    assert row["candidates"] == []
    assert row["embeddings"] == []


def test_payload_rejects_unknown_speaker_kind() -> None:
    import pytest
    from pydantic import ValidationError
    from legtrack_media.schemas import AssignSegmentsPayload, ReassignLabelPayload

    with pytest.raises(ValidationError):
        AssignSegmentsPayload(segment_indices=[1], correct_name="X Y", speaker_kind="senator")
    with pytest.raises(ValidationError):
        ReassignLabelPayload(diarization_label="A", correct_name="X Y", speaker_kind="staffer")
    # the four allowed kinds parse
    for k in ("witness", "agency", "lobbyist", "citizen"):
        assert AssignSegmentsPayload(segment_indices=[1], correct_name="X Y", speaker_kind=k).speaker_kind == k
