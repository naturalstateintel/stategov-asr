"""Voice-match + attribution-provenance helpers — pure, no DB."""

from __future__ import annotations

import uuid

from legtrack_media.speakers.profiles import (
    MODEL_VERSION,
    attribution_evidence,
    best_match,
)


def test_best_match_above_threshold() -> None:
    pid = uuid.uuid4()
    hit = best_match([1.0, 0.0], [(pid, [1.0, 0.0])], threshold=0.75)
    assert hit is not None and hit.legislator_id == pid


def test_best_match_below_threshold_is_none() -> None:
    pid = uuid.uuid4()
    assert best_match([1.0, 0.0], [(pid, [0.0, 1.0])], threshold=0.75) is None


def test_margin_default_is_off_behavior_preserved() -> None:
    # margin defaults to 0.0 — two near-tied profiles still return the top one,
    # exactly as before the runner-up gate existed (ingest path relies on this).
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [1.0, 0.0]), (p2, [0.999, 0.0447])]  # both well above 0.75
    hit = best_match([1.0, 0.0], profiles, threshold=0.75)
    assert hit is not None and hit.legislator_id == p1


def test_margin_blocks_ambiguous_runner_up() -> None:
    # Top and runner-up within `margin` cosine of each other → too ambiguous to
    # auto-attribute, so None (the label stays for human review).
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [1.0, 0.0]), (p2, [0.999, 0.0447])]  # gap ≈ 0.001
    assert best_match([1.0, 0.0], profiles, threshold=0.75, margin=0.05) is None


def test_margin_allows_clear_winner() -> None:
    # Runner-up is far below the top → gap exceeds margin → confident attribution.
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [1.0, 0.0]), (p2, [0.6, 0.8])]  # top 1.0 vs 0.6, gap 0.4
    hit = best_match([1.0, 0.0], profiles, threshold=0.75, margin=0.05)
    assert hit is not None and hit.legislator_id == p1


def test_margin_with_single_profile_has_no_runner_up() -> None:
    # Only one candidate — there is no runner-up to be ambiguous with, so the
    # margin gate never trips.
    pid = uuid.uuid4()
    hit = best_match([1.0, 0.0], [(pid, [1.0, 0.0])], threshold=0.75, margin=0.05)
    assert hit is not None and hit.legislator_id == pid


def test_margin_still_respects_threshold_first() -> None:
    # A clear winner that's nonetheless below threshold is still None — the
    # margin gate doesn't resurrect a sub-threshold match.
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [0.0, 1.0]), (p2, [0.0, -1.0])]  # both ~0 cosine to query
    assert best_match([1.0, 0.0], profiles, threshold=0.75, margin=0.05) is None


def test_attribution_evidence_shape() -> None:
    pid = uuid.uuid4()
    ev = attribution_evidence(pid, 0.83219, matched_at="2026-06-05T00:00:00+00:00")
    assert ev == {
        "voice_profile_id": str(pid),
        "similarity": 0.8322,  # rounded to 4dp
        "model_version": MODEL_VERSION,
        "matched_at": "2026-06-05T00:00:00+00:00",
    }


def test_attribution_evidence_autostamps_time() -> None:
    ev = attribution_evidence(uuid.uuid4(), 0.5)
    assert ev["matched_at"]  # ISO timestamp auto-filled when not supplied
    assert ev["model_version"] == MODEL_VERSION
