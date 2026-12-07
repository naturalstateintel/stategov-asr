"""Re-match decision logic — pure-function tests (no DB), mirroring the
worker enqueue tests in test_review_queue.py.

profile_kinds maps voice_profile_id -> (speaker_kind, legislator_id,
external_speaker_id). Both legislator- and external-kind matches now attribute
(transcript_segments carries external_speaker_id alongside legislator_id)."""

from __future__ import annotations

import uuid

from legtrack_media.rematch import decide_rematch


def test_resolves_a_legislator_match_above_threshold() -> None:
    leg, pid = uuid.uuid4(), uuid.uuid4()
    profiles = [(pid, [1.0, 0.0])]
    kinds = {pid: ("legislator", leg, None)}
    hit = decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75)
    assert hit is not None
    assert hit.kind == "legislator"
    assert hit.legislator_id == leg
    assert hit.external_speaker_id is None
    assert hit.profile_id == pid
    assert hit.similarity == 1.0


def test_below_threshold_stays_pending() -> None:
    pid = uuid.uuid4()
    profiles = [(pid, [0.0, 1.0])]  # orthogonal to the query → cosine 0
    kinds = {pid: ("legislator", uuid.uuid4(), None)}
    assert decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75) is None


def test_external_match_now_attributes() -> None:
    # An external speaker now HAS a home on the segment (external_speaker_id), so a
    # strong external voiceprint match auto-attributes just like a legislator does.
    ext, pid = uuid.uuid4(), uuid.uuid4()
    profiles = [(pid, [1.0, 0.0])]
    kinds = {pid: ("external", None, ext)}
    hit = decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75)
    assert hit is not None
    assert hit.kind == "external"
    assert hit.external_speaker_id == ext
    assert hit.legislator_id is None
    assert hit.profile_id == pid


def test_no_embeddings_returns_none() -> None:
    assert decide_rematch([], [(uuid.uuid4(), [1.0, 0.0])], {}, threshold=0.75) is None


def test_no_profiles_returns_none() -> None:
    assert decide_rematch([[1.0, 0.0]], [], {}, threshold=0.75) is None


def test_picks_the_nearest_legislator() -> None:
    leg1, leg2 = uuid.uuid4(), uuid.uuid4()
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [0.6, 0.8]), (p2, [1.0, 0.0])]  # p2 is the exact match
    kinds = {p1: ("legislator", leg1, None), p2: ("legislator", leg2, None)}
    hit = decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75)
    assert hit is not None
    assert hit.legislator_id == leg2


def test_margin_blocks_ambiguous_two_legislators() -> None:
    # Two DIFFERENT legislators score nearly the same — with a margin gate the
    # auto path must not guess; leave it pending for a human.
    leg1, leg2 = uuid.uuid4(), uuid.uuid4()
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [1.0, 0.0]), (p2, [0.999, 0.0447])]  # gap ≈ 0.001
    kinds = {p1: ("legislator", leg1, None), p2: ("legislator", leg2, None)}
    assert decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75, margin=0.05) is None


def test_margin_allows_a_clear_legislator_win() -> None:
    leg1, leg2 = uuid.uuid4(), uuid.uuid4()
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [1.0, 0.0]), (p2, [0.6, 0.8])]  # gap 0.4 ≫ margin
    kinds = {p1: ("legislator", leg1, None), p2: ("legislator", leg2, None)}
    hit = decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75, margin=0.05)
    assert hit is not None and hit.legislator_id == leg1


def test_margin_defaults_off() -> None:
    # Without an explicit margin the gate is disabled — the nearest legislator
    # wins even when a runner-up is close (preserves the CLI's prior behavior).
    leg1, leg2 = uuid.uuid4(), uuid.uuid4()
    p1, p2 = uuid.uuid4(), uuid.uuid4()
    profiles = [(p1, [1.0, 0.0]), (p2, [0.999, 0.0447])]
    kinds = {p1: ("legislator", leg1, None), p2: ("legislator", leg2, None)}
    hit = decide_rematch([[1.0, 0.0]], profiles, kinds, threshold=0.75)
    assert hit is not None and hit.legislator_id == leg1


def test_averages_multiple_clip_embeddings() -> None:
    # The label's stored embeddings are averaged (centroid) before matching, so a
    # consistent speaker across clips still lands on the right profile.
    leg, pid = uuid.uuid4(), uuid.uuid4()
    profiles = [(pid, [1.0, 0.0])]
    kinds = {pid: ("legislator", leg, None)}
    hit = decide_rematch([[1.0, 0.0], [0.9, 0.1], [0.95, 0.05]], profiles, kinds, threshold=0.9)
    assert hit is not None
    assert hit.legislator_id == leg
