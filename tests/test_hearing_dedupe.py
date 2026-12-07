"""Unit tests for the pure duplicate-hearing helpers (no Postgres).

The real-world shapes come straight from prod: the VPS emitted
`2026-02-18-alc-game-fish-state-police` AND
`2026-02-18-alc-game--fishstate-police` for one hearing (`&`/`/` punctuation),
plus a truncation variant (`...-counties-and-municipali`).
"""

from __future__ import annotations

import uuid
from datetime import date

from legtrack_media.hearing_dedupe import (
    HearingStats,
    dedupe_key,
    durations_prove_same_recording,
    pick_canonical,
)

D = date(2026, 2, 18)


def _stats(**over) -> HearingStats:
    base = dict(
        id=uuid.uuid4(),
        arkleg_hearing_id="2026-02-18-alc-game-fish-state-police",
        segment_count=0,
        moment_count=0,
        named_speaker_count=0,
        has_platform_link=False,
    )
    base.update(over)
    return HearingStats(**base)


class TestDedupeKey:
    def test_punctuation_variants_fold_to_one_key(self):
        # The two prod titles behind the slug pair differ only in how & and /
        # were rendered — both must group.
        a = dedupe_key("AR", D, "ALC-GAME & FISH/STATE POLICE")
        b = dedupe_key("AR", D, "ALC-GAME  FISH STATE POLICE")
        assert a == b
        assert a is not None

    def test_missing_date_or_title_is_unkeyable(self):
        assert dedupe_key("AR", None, "SOME COMMITTEE") is None
        assert dedupe_key("AR", D, None) is None
        assert dedupe_key("AR", D, "   ") is None

    def test_jurisdiction_scopes_the_key(self):
        assert dedupe_key("AR", D, "T") != dedupe_key("MS", D, "T")
        # Omitted jurisdiction defaults to AR (matches the ingest payload).
        assert dedupe_key(None, D, "T") == dedupe_key("ar", D, "T")

    def test_different_dates_never_group(self):
        assert dedupe_key("AR", D, "T") != dedupe_key("AR", date(2026, 2, 19), "T")


class TestDurationsProof:
    def test_all_equal_proves(self):
        assert durations_prove_same_recording([227000, 227000]) is True

    def test_mismatch_or_missing_fails(self):
        assert durations_prove_same_recording([227000, 227001]) is False
        assert durations_prove_same_recording([227000, None]) is False
        assert durations_prove_same_recording([]) is False


class TestPickCanonical:
    def test_most_segments_wins(self):
        rich = _stats(segment_count=350)
        poor = _stats(segment_count=167, moment_count=99, has_platform_link=True)
        assert pick_canonical([poor, rich]) is rich

    def test_moments_then_named_then_link_break_segment_ties(self):
        linked = _stats(segment_count=10, has_platform_link=True)
        unlinked = _stats(segment_count=10)
        assert pick_canonical([unlinked, linked]) is linked

        named = _stats(segment_count=10, named_speaker_count=5)
        assert pick_canonical([linked, named]) is named

        momentful = _stats(segment_count=10, moment_count=7)
        assert pick_canonical([named, momentful]) is momentful

    def test_non_truncated_slug_breaks_full_tie(self):
        full = _stats(arkleg_hearing_id="2026-03-12-x-counties-and-municipalities")
        truncated = _stats(arkleg_hearing_id="2026-03-12-x-counties-and-municipali")
        assert pick_canonical([truncated, full]) is full

    def test_deterministic_on_identical_stats(self):
        a, b = _stats(), _stats()
        expected = min([a, b], key=lambda s: str(s.id))
        assert pick_canonical([a, b]) is expected
        assert pick_canonical([b, a]) is expected
