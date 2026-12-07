"""Self-healing media↔platform hearing link resolution (read-only HTTP).

The AR VPS worker routinely calls `/internal/hearings/ready` with no
`arkleg_hearing_slug`, so slug lookup had nothing to resolve and the hearing
stayed unlinked until someone ran `scripts/backfill_platform_link.py` by hand
— fracturing the hearing into two half-populated pages in the product app.

This module closes that gap with ONE resolver used from two places:

  * `resolve_platform_link(title, date)` — called by `/internal/hearings/ready`
    at first ingest AND on re-ingest of a still-unlinked row.
  * `relink_unlinked()` — periodic sweep run from the worker poll loop over the
    unlinked backlog. Catches the ordering race where the VPS uploads a
    recording before the platform ingester has landed the meeting row.

Matching is the SAME fail-safe logic as the backfill (`hearing_link_match`):

  tier 1   `/api/committees/resolve-alias` → canonical name → derived slug →
           `/api/hearings/by-slug/{slug}`
  tier 2-3 same-date `/api/hearings?on_date=` rows → `pick_unique_match`
           (normalized description, then committee name; unique-match only).

A tie or no-match leaves the link NULL — visible-unlinked, never a wrong link
(trust P0). All platform access is read-only HTTP per the module contract
(media never touches platform tables); writes land on media's OWN rows.
"""

from __future__ import annotations

import logging
from datetime import date as date_t
from uuid import UUID

import httpx
from sqlalchemy import select, update

from .config import get_settings
from .db import session_scope
from .hearing_link_match import derive_slug, pick_unique_match
from .models import Hearing
from .platform import resolve_scheduled_meeting_by_slug

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT = 10.0
_PAGE_LIMIT = 200

# `(id, slug, description, committee_name)` — the row shape pick_unique_match
# expects, mirroring the backfill's same-date SQL.
MeetingRow = tuple[object, str | None, str | None, str | None]


async def resolve_canonical_committee(title: str) -> str | None:
    """Alias-resolve a media hearing title to platform's canonical committee name.

    404 (no alias) and any network/5xx failure both return None — the caller
    falls through to the description/committee matcher, and the sweep retries
    on its next pass.
    """
    base = get_settings().platform_api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            r = await client.get(
                f"{base}/api/committees/resolve-alias", params={"name": title}
            )
    except httpx.HTTPError as exc:
        logger.warning("platform resolve-alias %r: %s", title, exc)
        return None
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        logger.warning("platform resolve-alias %r -> %d", title, r.status_code)
        return None
    try:
        return r.json()["canonical_name"] or None
    except (KeyError, ValueError, TypeError) as exc:
        logger.warning("platform resolve-alias %r: bad response %s", title, exc)
        return None


async def fetch_meetings_on_date(d: date_t) -> list[MeetingRow]:
    """Same-date AR `scheduled_meetings` as `(id, slug, description,
    committee_name)` rows for `pick_unique_match`, paginated.

    Failures return [] — nothing links this round (fail-safe); the sweep
    retries next pass.
    """
    base = get_settings().platform_api_base.rstrip("/")
    rows: list[MeetingRow] = []
    offset = 0
    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            while True:
                r = await client.get(
                    f"{base}/api/hearings",
                    params={
                        "on_date": d.isoformat(),
                        "jurisdiction": "AR",
                        "limit": _PAGE_LIMIT,
                        "offset": offset,
                    },
                )
                r.raise_for_status()
                body = r.json()
                page = body.get("hearings") or []
                for h in page:
                    committee = h.get("committee") or {}
                    rows.append(
                        (
                            h.get("id"),
                            h.get("arkleg_hearing_slug"),
                            h.get("description"),
                            committee.get("name"),
                        )
                    )
                offset += len(page)
                if not page or offset >= int(body.get("total") or 0):
                    return rows
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        logger.warning("platform hearings on_date=%s: %s", d, exc)
        return []


class LinkResolver:
    """Per-run resolver with in-memory caches so a sweep over N hearings
    fetches each alias lookup and each date's meeting page once."""

    def __init__(self) -> None:
        self._canonical: dict[str, str | None] = {}
        self._meetings: dict[date_t, list[MeetingRow]] = {}

    async def _canonical_for(self, title: str) -> str | None:
        if title not in self._canonical:
            self._canonical[title] = await resolve_canonical_committee(title)
        return self._canonical[title]

    async def _meetings_on(self, d: date_t) -> list[MeetingRow]:
        if d not in self._meetings:
            self._meetings[d] = await fetch_meetings_on_date(d)
        return self._meetings[d]

    async def resolve(
        self, title: str, d: date_t
    ) -> tuple[UUID | None, str | None]:
        """Resolve one hearing to `(platform_scheduled_meeting_id, slug)`.

        Either element may be None. On no unique match the id is None but the
        slug may still be the alias-derived one — persisted so the unlinked
        state stays visible (same semantics as the backfill).
        """
        canonical = await self._canonical_for(title)

        derived = derive_slug(d, canonical) if canonical else None
        if derived:
            meeting_id = await resolve_scheduled_meeting_by_slug(derived)
            if meeting_id is not None:
                return meeting_id, derived

        picked = pick_unique_match(title, canonical, await self._meetings_on(d))
        if picked is not None:
            raw_id, platform_slug = picked
            try:
                return UUID(str(raw_id)), derived or platform_slug
            except (ValueError, TypeError):
                logger.warning("platform on_date match returned bad id %r", raw_id)
        return None, derived


async def resolve_platform_link(
    title: str, d: date_t
) -> tuple[UUID | None, str | None]:
    """One-shot resolve for the ingest path."""
    return await LinkResolver().resolve(title, d)


async def relink_unlinked(
    limit: int | None = None, dry_run: bool = False
) -> dict[str, int]:
    """One sweep pass: try to link every unlinked AR hearing with a title+date.

    Fill-NULL-only writes — never overwrites an existing link or slug, so it is
    idempotent and safe to run alongside ingest. MS hearings are excluded: the
    platform-side `ms_media_meetings` sync owns that join (by external id,
    which is stronger than any name match). Returns counters for logs/tests.
    """
    counters = {"candidates": 0, "linked": 0, "slug_only": 0, "unresolved": 0}
    resolver = LinkResolver()
    async with session_scope() as db:
        stmt = (
            select(Hearing.id, Hearing.title, Hearing.date, Hearing.arkleg_hearing_slug)
            .where(
                Hearing.platform_scheduled_meeting_id.is_(None),
                Hearing.title.is_not(None),
                Hearing.date.is_not(None),
                Hearing.jurisdiction == "AR",
            )
            .order_by(Hearing.date.desc())
        )
        if limit:
            stmt = stmt.limit(limit)
        rows = (await db.execute(stmt)).all()

        for h_id, title, d, existing_slug in rows:
            counters["candidates"] += 1
            meeting_id, slug = await resolver.resolve(title, d)
            if meeting_id is None and (slug is None or existing_slug is not None):
                counters["unresolved"] += 1
                continue
            outcome = "linked" if meeting_id is not None else "slug_only"
            if dry_run:
                counters[outcome] += 1
                continue
            values: dict[str, object] = {}
            if meeting_id is not None:
                values["platform_scheduled_meeting_id"] = meeting_id
            if slug is not None and existing_slug is None:
                values["arkleg_hearing_slug"] = slug
            # Re-check NULL in the WHERE so a concurrent ingest-side link wins.
            await db.execute(
                update(Hearing)
                .where(
                    Hearing.id == h_id,
                    Hearing.platform_scheduled_meeting_id.is_(None),
                )
                .values(**values)
            )
            counters[outcome] += 1
    return counters
