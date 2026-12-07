#!/usr/bin/env python3
"""Backfill `platform_scheduled_meeting_id` and `arkleg_hearing_slug` on
media hearings.

Step (f) of the media↔platform hearing join (C+aliases). See
`docs/media-platform-join-design.md`.

For each media `hearings` row that is missing the platform link or slug:

  1. Normalize the title; look up the canonical committee name in
     platform's `committee_aliases` table.
  2. Derive the slug = `YYYY-MM-DD-<slugified-canonical>` using the
     hearing date in AR-local time.
  3. Look up the matching row in platform's `scheduled_meetings` by slug.
  4. Update the media row with both fields. If platform has no
     scheduled-meeting row for that slug, persist the slug anyway —
     visible-unlinked state is the design (panel: never silent gaps).

Connects to both DBs directly. Idempotent: re-running skips rows where
the link is already set. Dry-run mode reports counts without writes.

Env:
  PLATFORM_DATABASE_URL  — platform Postgres connection (async URL)
  MEDIA_DATABASE_URL     — media Postgres connection (async URL)
  Or fall back to DATABASE_URL for media (matches container runtime).

Usage:
  uv run python -m scripts.backfill_platform_link --dry-run
  uv run python -m scripts.backfill_platform_link
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from dataclasses import dataclass
from datetime import date as date_t
from uuid import UUID

from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from legtrack_media.hearing_link_match import (
    derive_slug,
    normalize,
    pick_unique_match,
)
from legtrack_media.models import Hearing

logger = logging.getLogger(__name__)


@dataclass
class Stats:
    candidates: int = 0
    resolved_canonical: int = 0
    resolved_by_description: int = 0
    matched_platform_meeting: int = 0
    wrote_link_and_slug: int = 0
    wrote_link_only: int = 0
    wrote_slug_only: int = 0
    skipped_unresolved: int = 0
    skipped_no_title_or_date: int = 0
    already_linked: int = 0


async def load_alias_map(platform_db: AsyncSession) -> dict[str, str]:
    """`normalized_alias → canonical_committee_name`, deduped across sessions.

    Committees with the same arkleg_committee_id carry the same name
    across sessions, so dedup-by-normalized is safe.
    """
    rows = (
        await platform_db.execute(
            text(
                """
                SELECT DISTINCT a.normalized, c.name
                  FROM committee_aliases a
                  JOIN committees c ON c.id = a.committee_id
                """
            )
        )
    ).all()
    out: dict[str, str] = {}
    collisions: list[tuple[str, str, str]] = []
    for normalized, canonical in rows:
        prev = out.get(normalized)
        if prev is None:
            out[normalized] = canonical
        elif prev != canonical:
            collisions.append((normalized, prev, canonical))
    if collisions:
        # An alias that resolves to different canonical names in
        # different sessions — usually a committee rename. Log so we
        # know it happened, but keep the first-seen entry deterministically.
        for n, a, b in collisions[:5]:
            logger.warning(
                "alias collision %r: %r vs %r (using first)", n, a, b
            )
        logger.warning("%d total alias collisions", len(collisions))
    return out


async def lookup_meeting_by_slug(
    platform_db: AsyncSession, slug: str
) -> UUID | None:
    row = (
        await platform_db.execute(
            text(
                "SELECT id FROM scheduled_meetings WHERE arkleg_hearing_slug = :s"
            ),
            {"s": slug},
        )
    ).first()
    return UUID(str(row[0])) if row else None


async def lookup_meeting_by_description(
    platform_db: AsyncSession,
    title: str,
    d: date_t,
    canonical: str | None = None,
) -> tuple[UUID, str | None] | None:
    """Fallback matcher for media titles that don't resolve via the derived
    slug (tier 1). Loads ALL same-date `scheduled_meetings` and matches in
    Python (see `pick_unique_match`) so cosmetic punctuation/whitespace
    differences don't block an obvious link. Two tiers, each unique-only:

      * `description` == media title (normalized) — catches joint composites
        and floor sessions (NULL `committee_id`, so no derived slug).
      * committee name == alias-resolved `canonical` (normalized).

    Returns `(meeting_id, slug_or_None)` on a UNIQUE match, None otherwise.
    A tie fails safe to None rather than risk a wrong link (trust P0).
    """
    rows = (
        await platform_db.execute(
            text(
                """
                SELECT sm.id, sm.arkleg_hearing_slug, sm.description, c.name
                  FROM scheduled_meetings sm
             LEFT JOIN committees c ON c.id = sm.committee_id
                 WHERE (sm.meeting_date AT TIME ZONE 'America/Chicago')::date = :d
                """
            ),
            {"d": d},
        )
    ).all()
    picked = pick_unique_match(title, canonical, [tuple(r) for r in rows])
    if picked is None:
        return None
    meeting_id, slug = picked
    return UUID(str(meeting_id)), (str(slug) if slug is not None else None)


async def run(dry_run: bool) -> Stats:
    platform_url = os.environ["PLATFORM_DATABASE_URL"]
    media_url = os.environ.get("MEDIA_DATABASE_URL") or os.environ["DATABASE_URL"]
    platform_engine = create_async_engine(platform_url)
    media_engine = create_async_engine(media_url)
    stats = Stats()
    try:
        async with platform_engine.connect() as platform_db:
            alias_map = await load_alias_map(platform_db)
            logger.info("loaded %d aliases", len(alias_map))

            async with media_engine.begin() as media_db:
                # Candidates: unlinked OR missing-slug rows that have
                # enough info to attempt a match.
                rows = (
                    await media_db.execute(
                        select(
                            Hearing.id,
                            Hearing.title,
                            Hearing.date,
                            Hearing.platform_scheduled_meeting_id,
                            Hearing.arkleg_hearing_slug,
                        ).where(
                            (Hearing.platform_scheduled_meeting_id.is_(None))
                            | (Hearing.arkleg_hearing_slug.is_(None))
                        )
                    )
                ).all()

                for h_id, title, d, link, slug in rows:
                    stats.candidates += 1
                    if link is not None and slug is not None:
                        stats.already_linked += 1
                        continue
                    if not title or not d:
                        stats.skipped_no_title_or_date += 1
                        continue

                    new_slug: str | None = slug
                    new_link: UUID | None = link

                    canonical = alias_map.get(normalize(title))
                    if canonical:
                        # Tier 1: alias-resolved canonical name → deterministic
                        # slug → platform meeting by slug.
                        new_slug = new_slug or derive_slug(d, canonical)
                        resolved = new_link or await lookup_meeting_by_slug(
                            platform_db, new_slug
                        )
                        if resolved is not None:
                            stats.resolved_canonical += 1
                            new_link = resolved

                    if new_link is None:
                        # Tiers 2-3: same-date meeting whose description matches
                        # the media title, else whose committee matches the
                        # resolved canonical — both normalized so cosmetic
                        # punctuation/whitespace differences don't block the
                        # link. Also catches floor sessions and joint composites
                        # (NULL committee_id, so no derived slug). A brand-new
                        # hearing the VPS ingested WITHOUT a slug lands here.
                        match = await lookup_meeting_by_description(
                            platform_db, title, d, canonical
                        )
                        if match is None:
                            stats.skipped_unresolved += 1
                            logger.info(
                                "unresolved (slug + description + committee): "
                                "%r (date %s)",
                                title,
                                d,
                            )
                            continue
                        stats.resolved_by_description += 1
                        meeting_id, platform_slug = match
                        new_link = meeting_id
                        new_slug = new_slug or platform_slug

                    if new_link is not None:
                        stats.matched_platform_meeting += 1

                    if dry_run:
                        if new_link is not None and new_slug is not None:
                            stats.wrote_link_and_slug += 1
                        elif new_link is not None:
                            stats.wrote_link_only += 1
                        else:
                            stats.wrote_slug_only += 1
                        continue

                    await media_db.execute(
                        update(Hearing)
                        .where(Hearing.id == h_id)
                        .values(
                            arkleg_hearing_slug=new_slug,
                            platform_scheduled_meeting_id=new_link,
                        )
                    )
                    if new_link is not None and new_slug is not None:
                        stats.wrote_link_and_slug += 1
                    elif new_link is not None:
                        stats.wrote_link_only += 1
                    else:
                        stats.wrote_slug_only += 1

                if dry_run:
                    await media_db.rollback()
    finally:
        await platform_engine.dispose()
        await media_engine.dispose()
    return stats


def _cli() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    stats = asyncio.run(run(dry_run=args.dry_run))
    print()
    print(f"candidates:                  {stats.candidates}")
    print(f"  already linked + slugged:  {stats.already_linked}")
    print(f"  skipped (no title/date):   {stats.skipped_no_title_or_date}")
    print(f"  skipped (unresolvable):    {stats.skipped_unresolved}")
    print(f"  resolved canonical:        {stats.resolved_canonical}")
    print(f"  resolved by description:   {stats.resolved_by_description}")
    print(f"  matched platform meeting:  {stats.matched_platform_meeting}")
    print(f"    wrote link + slug:       {stats.wrote_link_and_slug}")
    print(f"    wrote link only:         {stats.wrote_link_only}")
    print(f"    wrote slug only:         {stats.wrote_slug_only}")
    if args.dry_run:
        print("(dry run — no changes committed)")


if __name__ == "__main__":
    _cli()
