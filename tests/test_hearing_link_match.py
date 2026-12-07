"""Pure-function tests for the media↔platform hearing matcher (no DB),
mirroring the pure decision tests in test_rematch.py.

Regression anchor: the live hearing PUBLIC HEALTH WELFARE AND LABOR
COMMITTEE-SENATE AND HOUSE (2026-07-01) shipped with a NULL
platform_scheduled_meeting_id AND a NULL arkleg_hearing_slug, so tier 1
(slug) had nothing to resolve. Its media title is verbatim-equal to the
platform meeting's `description`, so the tier-2 description match must link it.
"""

from __future__ import annotations

from legtrack_media.hearing_link_match import (
    derive_slug,
    norm_for_match,
    normalize,
    pick_unique_match,
)

# A same-date scheduled_meetings row as the backfill loads it:
# (id, slug, description, committee_name).
MEETING = "89a753c5-23c2-40a5-98ae-4bc865e51a15"
SLUG = "2026-07-01-public-health-welfare-and-labor-committee-senate"


def test_norm_for_match_folds_case_punctuation_and_whitespace() -> None:
    a = norm_for_match("PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE")
    b = norm_for_match("public health  welfare and labor committee-senate")
    assert a == b == "public health welfare and labor committee senate"


def test_description_match_links_verbatim_title() -> None:
    """The exact regression: title == description, slug/committee absent."""
    rows = [
        (MEETING, SLUG, "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE", None),
    ]
    hit = pick_unique_match(
        "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE", None, rows
    )
    assert hit == (MEETING, SLUG)


def test_description_match_tolerates_cosmetic_punctuation() -> None:
    rows = [
        (MEETING, SLUG, "Public Health, Welfare & Labor Committee - Senate", None),
    ]
    hit = pick_unique_match(
        "PUBLIC HEALTH WELFARE & LABOR COMMITTEE-SENATE", None, rows
    )
    assert hit == (MEETING, SLUG)


def test_committee_fallback_when_description_differs() -> None:
    """Description doesn't match, but the alias-resolved canonical committee
    name does — tier 3 links it."""
    rows = [
        (MEETING, SLUG, "MEETING OF THE PUBLIC HEALTH COMMITTEE (RESCHEDULED)",
         "PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE"),
    ]
    hit = pick_unique_match(
        "SOME UNRELATED MEDIA TITLE",
        "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE",
        rows,
    )
    assert hit == (MEETING, SLUG)


def test_description_tier_beats_committee_tier() -> None:
    other = "11111111-1111-1111-1111-111111111111"
    rows = [
        (MEETING, SLUG, "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE", "X"),
        (other, "other-slug", "UNRELATED", "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE"),
    ]
    hit = pick_unique_match(
        "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE",
        "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE",
        rows,
    )
    assert hit == (MEETING, SLUG)


def test_ambiguous_description_fails_safe_to_none() -> None:
    """Two same-date meetings with the same description → never guess."""
    rows = [
        (MEETING, SLUG, "JOINT BUDGET COMMITTEE", None),
        ("22222222-2222-2222-2222-222222222222", "s2", "Joint Budget Committee", None),
    ]
    assert pick_unique_match("JOINT BUDGET COMMITTEE", None, rows) is None


def test_no_match_returns_none() -> None:
    rows = [(MEETING, SLUG, "REVENUE AND TAXATION", None)]
    assert pick_unique_match("EDUCATION COMMITTEE", None, rows) is None
    assert pick_unique_match("EDUCATION COMMITTEE", "EDUCATION COMMITTEE", rows) is None


def test_empty_candidates_returns_none() -> None:
    assert pick_unique_match("ANYTHING", "ANYTHING", []) is None


def test_null_slug_is_returned_as_none() -> None:
    """A NULL-committee joint composite has no slug — link by id, slug stays None."""
    rows = [(MEETING, None, "HOUSE CONVENES", None)]
    hit = pick_unique_match("HOUSE CONVENES", None, rows)
    assert hit == (MEETING, None)


def test_derive_slug_matches_platform_shape() -> None:
    from datetime import date

    assert derive_slug(
        date(2026, 7, 1), "PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE"
    ) == "2026-07-01-public-health-welfare-and-labor-committee-senate"


def test_normalize_is_upper_ws_collapsed() -> None:
    assert normalize("  public   health  ") == "PUBLIC HEALTH"
