"""Pure matching helpers for the media↔platform hearing join (C+aliases).

Extracted from `scripts/backfill_platform_link.py` so the logic is importable
by the backfill AND unit-testable without a Postgres. See
`docs/media-platform-join-design.md`.

The join has three tiers, each fail-safe (a tie NEVER guesses — visible-unlinked
beats a wrong link; trust P0):

  1. alias-resolved committee → deterministic slug → platform `arkleg_hearing_slug`
  2. same-date platform meeting whose `description` equals the media title
  3. same-date platform meeting whose committee name equals the resolved canonical

Tiers 2 and 3 compare with `norm_for_match`, a case/punctuation/whitespace-
insensitive key, so cosmetic differences (commas, spaced vs unspaced hyphens,
doubled spaces) don't block a link that is otherwise obviously the same meeting.
That is the "loosen the matcher" fix: media titles and platform descriptions for
the same hearing routinely differ only by punctuation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import date as date_t
from typing import TypeVar

_SLUG_SUB = re.compile(r"[^a-z0-9]+")
_NORMALIZE_WS = re.compile(r"\s+")
# Collapse every run of non-alphanumerics to a single space — the comparison key
# for descriptions and committee names. Kept separate from `slugify` (which joins
# with hyphens for the deterministic slug) so the two intents can't drift.
_MATCH_SUB = re.compile(r"[^a-z0-9]+")

Id = TypeVar("Id")


def normalize(name: str) -> str:
    """Mirror of platform's seeder normalize() — uppercase + collapse ws.

    Used as the key into the committee alias map (tier 1).
    """
    return _NORMALIZE_WS.sub(" ", name.strip().upper())


def slugify(name: str) -> str:
    """Mirror of `legtrack_platform.workers.hearing_slug.slugify_committee_name`."""
    return _SLUG_SUB.sub("-", name.lower()).strip("-")


def derive_slug(d: date_t, canonical_name: str) -> str:
    return f"{d.isoformat()}-{slugify(canonical_name)}"


def norm_for_match(s: str) -> str:
    """Case/punctuation/whitespace-insensitive comparison key.

    "PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE" and
    "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE" both fold to
    "public health welfare and labor committee senate".
    """
    return _MATCH_SUB.sub(" ", s.lower()).strip()


def pick_unique_match(
    media_title: str | None,
    canonical: str | None,
    rows: Iterable[Sequence[object]],
) -> tuple[object, str | None] | None:
    """Pick the UNIQUE same-date platform meeting a media hearing links to.

    `rows` = same-date `scheduled_meetings` as `(id, slug, description,
    committee_name)`. Returns `(id, slug)` or None. Two tiers, each fail-safe:

      1. `description` == media title (normalized). >1 hit ⇒ None (ambiguous).
      2. `committee_name` == alias-resolved `canonical` (normalized), unique only.

    A tie or no match returns None so the backfill leaves the row visibly
    unlinked rather than risk attaching a recording to the wrong hearing.
    """
    materialized = [tuple(r) for r in rows]

    key = norm_for_match(media_title) if media_title else ""
    if key:
        desc_hits = [
            r for r in materialized if r[2] and norm_for_match(str(r[2])) == key
        ]
        if len(desc_hits) == 1:
            return desc_hits[0][0], _slug_of(desc_hits[0])
        if len(desc_hits) > 1:
            # Two real meetings share a description on one day — do not guess.
            return None

    if canonical:
        ckey = norm_for_match(canonical)
        com_hits = [
            r for r in materialized if r[3] and norm_for_match(str(r[3])) == ckey
        ]
        if len(com_hits) == 1:
            return com_hits[0][0], _slug_of(com_hits[0])

    return None


def _slug_of(row: Sequence[object]) -> str | None:
    slug = row[1]
    return str(slug) if slug is not None else None
