"""Unit tests for the self-healing media↔platform link resolver.

Pure — no DB, no network. The HTTP fetchers (`resolve_canonical_committee`,
`fetch_meetings_on_date`, `resolve_scheduled_meeting_by_slug`) are
monkeypatched. Pins the tier ordering (alias-slug before description before
committee), the unique-match-only fail-safety (a tie or no-match NEVER
guesses), and the per-run caching that keeps the sweep's platform fan-out to
one fetch per title and per date.
"""

from __future__ import annotations

import uuid
from datetime import date

import legtrack_media.platform_link as pl

MEETING = uuid.uuid4()
OTHER = uuid.uuid4()
D = date(2026, 7, 1)

# The real fracture case (docs/plan.md 2026-07-02): media title and platform
# description differ only by punctuation/spacing.
TITLE = "PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE AND HOUSE"
DESC = "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE"


def _install(monkeypatch, *, canonical=None, by_slug=None, meetings=()):
    """Stub the three platform fetchers; return per-fetcher call counters."""
    calls = {"canonical": 0, "by_slug": 0, "meetings": 0}

    async def fake_canonical(title):
        calls["canonical"] += 1
        return canonical

    async def fake_by_slug(slug):
        calls["by_slug"] += 1
        return by_slug

    async def fake_meetings(d):
        calls["meetings"] += 1
        return list(meetings)

    monkeypatch.setattr(pl, "resolve_canonical_committee", fake_canonical)
    monkeypatch.setattr(pl, "resolve_scheduled_meeting_by_slug", fake_by_slug)
    monkeypatch.setattr(pl, "fetch_meetings_on_date", fake_meetings)
    return calls


async def test_tier1_alias_slug_links_without_touching_meetings(monkeypatch):
    calls = _install(
        monkeypatch, canonical="PUBLIC HEALTH- SENATE AND HOUSE", by_slug=MEETING
    )
    got = await pl.resolve_platform_link(TITLE, D)
    assert got == (MEETING, "2026-07-01-public-health-senate-and-house")
    assert calls["meetings"] == 0


async def test_description_match_links_new_hearing(monkeypatch):
    _install(
        monkeypatch,
        meetings=[
            (str(MEETING), "2026-07-01-public-health", DESC, None),
            (str(OTHER), None, "JOINT ENERGY COMMITTEE", "JOINT ENERGY"),
        ],
    )
    got = await pl.resolve_platform_link(TITLE, D)
    assert got == (MEETING, "2026-07-01-public-health")


async def test_derived_slug_wins_over_platform_row_slug(monkeypatch):
    # Alias resolved but the derived slug misses (meeting row predates slug
    # backfill) — the description tier links, and the alias-derived slug is
    # what gets persisted.
    _install(
        monkeypatch,
        canonical="PUBLIC HEALTH- SENATE AND HOUSE",
        by_slug=None,
        meetings=[(str(MEETING), "row-slug", DESC, None)],
    )
    got = await pl.resolve_platform_link(TITLE, D)
    assert got == (MEETING, "2026-07-01-public-health-senate-and-house")


async def test_committee_tier_links_when_description_differs(monkeypatch):
    _install(
        monkeypatch,
        canonical="JOINT PERFORMANCE REVIEW",
        by_slug=None,
        meetings=[
            (str(MEETING), "s", "AGENDA POSTED LATER", "JOINT PERFORMANCE REVIEW"),
            (str(OTHER), None, "SOMETHING ELSE", "JOINT ENERGY"),
        ],
    )
    meeting_id, _slug = await pl.resolve_platform_link(TITLE, D)
    assert meeting_id == MEETING


async def test_ambiguous_description_stays_null(monkeypatch):
    _install(
        monkeypatch,
        meetings=[
            (str(MEETING), None, DESC, None),
            (str(OTHER), None, DESC, None),
        ],
    )
    assert await pl.resolve_platform_link(TITLE, D) == (None, None)


async def test_no_match_returns_derived_slug_only(monkeypatch):
    # Alias resolves (so the slug is derivable + persistable) but platform has
    # no meeting row yet — visible-unlinked, retried by the sweep later.
    _install(
        monkeypatch,
        canonical="PUBLIC HEALTH- SENATE AND HOUSE",
        by_slug=None,
        meetings=[(str(OTHER), None, "SOMETHING ELSE", "JOINT ENERGY")],
    )
    assert await pl.resolve_platform_link(TITLE, D) == (
        None,
        "2026-07-01-public-health-senate-and-house",
    )


async def test_no_alias_no_match_returns_nothing(monkeypatch):
    _install(monkeypatch, meetings=[])
    assert await pl.resolve_platform_link(TITLE, D) == (None, None)


async def test_resolver_caches_per_title_and_date(monkeypatch):
    calls = _install(monkeypatch, meetings=[])
    resolver = pl.LinkResolver()
    await resolver.resolve(TITLE, D)
    await resolver.resolve(TITLE, D)
    await resolver.resolve("HOUSE CAUCUS", D)
    assert calls["canonical"] == 2  # one per distinct title
    assert calls["meetings"] == 1  # one per distinct date


async def test_bad_meeting_id_fails_safe(monkeypatch):
    _install(monkeypatch, meetings=[("not-a-uuid", None, DESC, None)])
    assert await pl.resolve_platform_link(TITLE, D) == (None, None)
