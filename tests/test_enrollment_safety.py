"""Guards on the enrollment path: never let a multi-voice span become a voiceprint.

The Wardlaw profile was a single 293-second diarization span whose two embeddings
agreed at +0.212 — several people in one clip. It silently poisoned every
comparison involving him until it was found by hand. Genuine same-speaker
agreement on this corpus averages +0.752. These tests encode that lesson so the
same clip can never be enrolled again.

Pure functions, no DB.
"""

from __future__ import annotations

import math

from legtrack_media.speakers.enrollment import clip_spans, single_voice_core


def vec(*xs: float) -> list[float]:
    """L2-normalized so cosine is the dot product and the numbers are readable."""
    n = math.sqrt(sum(x * x for x in xs))
    return [x / n for x in xs]


# Three mutually-agreeing vectors (one speaker) plus one that points elsewhere.
A1 = vec(1.0, 0.05, 0.0)
A2 = vec(1.0, 0.10, 0.02)
A3 = vec(0.98, 0.02, 0.05)
B1 = vec(0.0, 0.05, 1.0)      # a different voice entirely


def test_clean_enrollment_loses_nothing():
    kept, rejected, coherence = single_voice_core([A1, A2, A3], min_coherence=0.45)
    assert len(kept) == 3
    assert rejected == []
    assert coherence > 0.9


def test_intruder_is_dropped_not_enrolled():
    kept, rejected, coherence = single_voice_core([A1, A2, A3, B1], min_coherence=0.45)
    assert len(kept) == 3
    assert len(rejected) == 1
    assert rejected[0] == B1
    assert coherence > 0.9


def test_multi_voice_blob_is_refused_entirely():
    # The Wardlaw shape: two embeddings that do not agree with each other. There is
    # no majority to appeal to, so the pair must be rejected rather than averaged
    # into a profile.
    kept, rejected, coherence = single_voice_core([A1, B1], min_coherence=0.45)
    assert kept == []
    assert len(rejected) == 2
    assert coherence < 0.45


def test_coherent_pair_is_accepted():
    kept, rejected, coherence = single_voice_core([A1, A2], min_coherence=0.45)
    assert len(kept) == 2
    assert rejected == []
    assert coherence > 0.9


def test_nothing_coheres_means_refuse():
    C1 = vec(0.0, 1.0, 0.0)
    kept, rejected, _ = single_voice_core([A1, B1, C1], min_coherence=0.45)
    assert kept == []            # no two of these are the same speaker
    assert len(rejected) == 3


def test_single_embedding_passes_through():
    # One embedding cannot be checked against anything; the gate must not invent a
    # verdict, and must not drop the only sample we have.
    kept, rejected, coherence = single_voice_core([A1], min_coherence=0.45)
    assert kept == [A1]
    assert rejected == []
    assert coherence == 1.0


# --- clip time provenance ---------------------------------------------------


def test_spans_are_subdivided_not_duplicated():
    # The old bug: every embedding from one queue item claimed the item's FULL
    # range, so Wardlaw's two clips both read 140070-433140 and per-clip time
    # provenance was meaningless.
    spans = clip_spans(3, 1000, 4000)
    assert spans == [(1000, 2000), (2000, 3000), (3000, 4000)]
    assert len({s for s in spans}) == 3


def test_spans_are_ordered_and_non_overlapping():
    spans = clip_spans(5, 140_070, 433_140)
    assert spans[0][0] == 140_070
    assert spans[-1][1] == 433_140
    for (s1, e1), (s2, _e2) in zip(spans, spans[1:]):
        assert s1 < e1 <= s2


def test_single_span_keeps_the_real_range():
    assert clip_spans(1, 500, 900) == [(500, 900)]


def test_degenerate_range_does_not_crash():
    assert clip_spans(2, 0, 0) == [(0, 0), (0, 0)]
    assert clip_spans(0, 10, 20) == []
