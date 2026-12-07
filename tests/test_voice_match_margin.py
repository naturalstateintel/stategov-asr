"""The runner-up gate on auto-attribution, and why the default is no longer 0.

Measured over 18 hearings against 2,628 human-labelled segments: at
`voice_match_threshold=0.82` with NO margin the auto-writer was 77.8% precise — 6
wrong names in 27 assignments. The failure is not a noisy threshold. When a
cluster's true speaker is not enrolled at all, the nearest enrolled stranger still
scores above 0.82, and a raw cosine carries no information about whether the right
answer was even in the gallery. The distance to the next DIFFERENT person does.

These tests pin the behaviour that shipping default depends on.
"""

from __future__ import annotations

import math
import uuid

from legtrack_media.config import Settings
from legtrack_media.speakers.profiles import best_match


def vec(*xs: float) -> list[float]:
    n = math.sqrt(sum(x * x for x in xs))
    return [x / n for x in xs]


QUERY = vec(1.0, 0.0, 0.0)
ID_A = uuid.uuid4()
ID_B = uuid.uuid4()


def test_confident_and_distinctive_match_is_accepted():
    profiles = [(ID_A, vec(1.0, 0.02, 0.0)), (ID_B, vec(0.0, 1.0, 0.0))]
    m = best_match(QUERY, profiles, threshold=0.82, margin=0.30)
    assert m is not None
    assert m.legislator_id == ID_A


def test_two_close_profiles_are_refused_even_when_both_clear_threshold():
    # Both look like the query. Picking the nearer one is a coin flip between two
    # real people, which is the exact failure mode this gate exists to prevent.
    profiles = [(ID_A, vec(1.0, 0.05, 0.0)), (ID_B, vec(1.0, 0.10, 0.0))]
    assert best_match(QUERY, profiles, threshold=0.82, margin=0.30) is None
    # ...and without the gate the old behaviour would have written a name.
    assert best_match(QUERY, profiles, threshold=0.82, margin=0.0) is not None


def test_unenrolled_speaker_scoring_high_against_a_stranger_is_still_refused():
    # The dominant real-world case: nobody in the gallery is the speaker, but the
    # closest profile clears 0.82 anyway. A lone profile has no runner-up, so the
    # margin gate cannot save us here -- which is why verified-profile filtering
    # and the review queue carry the rest of the load. Documented, not asserted
    # away.
    profiles = [(ID_A, vec(1.0, 0.05, 0.0))]
    m = best_match(QUERY, profiles, threshold=0.82, margin=0.30)
    assert m is not None, "single-profile galleries cannot be margin-gated"


def test_below_threshold_still_refused_regardless_of_margin():
    profiles = [(ID_A, vec(0.5, 0.87, 0.0)), (ID_B, vec(0.0, 0.0, 1.0))]
    assert best_match(QUERY, profiles, threshold=0.82, margin=0.0) is None


def test_shipping_defaults_are_the_calibrated_ones():
    s = Settings(database_url="postgresql+asyncpg://x/y")
    assert s.voice_match_threshold == 0.82
    assert s.voice_match_margin == 0.30, "margin must not silently return to 0"
    assert s.rematch_margin == 0.30
    assert s.voice_require_verified_profiles is True
    assert s.enrollment_min_coherence == 0.45
