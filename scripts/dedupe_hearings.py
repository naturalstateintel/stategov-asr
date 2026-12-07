"""One-time backfill: supersede duplicate Hearing rows (0021).

The VPS/SLIQ ingester emitted inconsistent ``arkleg_hearing_id`` slugs for the
same physical hearing (punctuation + truncation), so ``/internal/hearings/
ready`` inserted second rows — measured 2026-07 at ~28 duplicate groups in the
newest 200 hearings, doubling every hearing surface including the clip feed.

SUPERSEDE, never delete: groups by ``(jurisdiction, date, norm_for_match
(title))``, acts ONLY on groups where every row carries the same duration_ms
(proves one recording — differing/missing durations are logged and skipped for
human review, they could be real morning/afternoon sessions), picks the
canonical row deterministically (most segments, then moments, then named
speakers, then platform link, then non-truncated slug), COALESCEs a loser-only
platform link/slug onto the canonical, and points the losers'
``superseded_by_hearing_id`` at it. Child rows stay attached to the hidden
shadow row — reversible (set the column back to NULL) and no dangling refs.

Idempotent: already-superseded rows are excluded from grouping, so a re-run
is a no-op. Dry-run by default; --apply commits.

  uv run python scripts/dedupe_hearings.py           # dry-run: show the plan
  uv run python scripts/dedupe_hearings.py --apply
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from collections import defaultdict

from sqlalchemy import func, or_, select, update

from legtrack_media.db import sessionmaker
from legtrack_media.hearing_dedupe import (
    HearingStats,
    dedupe_key,
    durations_prove_same_recording,
    pick_canonical,
)
from legtrack_media.models import Hearing, HearingMoment, TranscriptSegment

log = logging.getLogger("dedupe_hearings")


async def _stats_for(db, hearings: list[Hearing]) -> list[HearingStats]:
    out: list[HearingStats] = []
    for h in hearings:
        seg_count = (
            await db.execute(
                select(func.count())
                .select_from(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == h.id)
            )
        ).scalar_one()
        named_count = (
            await db.execute(
                select(func.count())
                .select_from(TranscriptSegment)
                .where(
                    TranscriptSegment.hearing_id == h.id,
                    or_(
                        TranscriptSegment.legislator_id.is_not(None),
                        TranscriptSegment.external_speaker_id.is_not(None),
                    ),
                )
            )
        ).scalar_one()
        moment_count = (
            await db.execute(
                select(func.count())
                .select_from(HearingMoment)
                .where(HearingMoment.hearing_id == h.id)
            )
        ).scalar_one()
        out.append(
            HearingStats(
                id=h.id,
                arkleg_hearing_id=h.arkleg_hearing_id,
                segment_count=seg_count,
                moment_count=moment_count,
                named_speaker_count=named_count,
                has_platform_link=h.platform_scheduled_meeting_id is not None,
            )
        )
    return out


async def sweep(*, apply: bool) -> dict:
    sm = sessionmaker()
    summary = {"groups": 0, "superseded": 0, "skipped_duration": 0}

    async with sm() as db:
        rows = list(
            (
                await db.execute(
                    select(Hearing).where(Hearing.superseded_by_hearing_id.is_(None))
                )
            )
            .scalars()
            .all()
        )
        groups: dict[tuple, list[Hearing]] = defaultdict(list)
        for h in rows:
            key = dedupe_key(h.jurisdiction, h.date, h.title)
            if key is not None:
                groups[key].append(h)

        for key, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            if not durations_prove_same_recording([m.duration_ms for m in members]):
                summary["skipped_duration"] += 1
                log.warning(
                    "SKIP (durations differ/missing — possibly distinct sessions) "
                    "%s: %s",
                    key,
                    [(m.arkleg_hearing_id, m.duration_ms) for m in members],
                )
                continue

            summary["groups"] += 1
            stats = await _stats_for(db, members)
            canonical = pick_canonical(stats)
            by_id = {m.id: m for m in members}
            canonical_row = by_id[canonical.id]
            losers = [s for s in stats if s.id != canonical.id]

            log.info(
                "group %s -> canonical %s (segs=%d moments=%d named=%d linked=%s) "
                "supersedes %s",
                key,
                canonical.arkleg_hearing_id,
                canonical.segment_count,
                canonical.moment_count,
                canonical.named_speaker_count,
                canonical.has_platform_link,
                [
                    (s.arkleg_hearing_id, s.segment_count, s.moment_count)
                    for s in losers
                ],
            )

            if not apply:
                summary["superseded"] += len(losers)
                continue

            # A loser-only platform link/slug moves onto the canonical
            # (fill NULLs only — an established link is never overwritten).
            if canonical_row.platform_scheduled_meeting_id is None:
                donor = next(
                    (
                        by_id[s.id]
                        for s in losers
                        if by_id[s.id].platform_scheduled_meeting_id is not None
                    ),
                    None,
                )
                if donor is not None:
                    canonical_row.platform_scheduled_meeting_id = (
                        donor.platform_scheduled_meeting_id
                    )
            if canonical_row.arkleg_hearing_slug is None:
                donor = next(
                    (
                        by_id[s.id]
                        for s in losers
                        if by_id[s.id].arkleg_hearing_slug is not None
                    ),
                    None,
                )
                if donor is not None:
                    canonical_row.arkleg_hearing_slug = donor.arkleg_hearing_slug

            await db.execute(
                update(Hearing)
                .where(Hearing.id.in_([s.id for s in losers]))
                .values(superseded_by_hearing_id=canonical.id)
            )
            summary["superseded"] += len(losers)

        if apply:
            await db.commit()
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the supersede pointers (default: dry-run, print the plan)",
    )
    args = parser.parse_args()
    summary = asyncio.run(sweep(apply=args.apply))
    mode = "APPLIED" if args.apply else "DRY-RUN"
    log.info(
        "%s: %d duplicate groups, %d rows superseded, %d groups skipped "
        "(duration mismatch/missing)",
        mode,
        summary["groups"],
        summary["superseded"],
        summary["skipped_duration"],
    )


if __name__ == "__main__":
    main()
