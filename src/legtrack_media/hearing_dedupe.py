"""Pure helpers for duplicate-hearing detection + canonical pick.

The VPS/SLIQ ingester emits inconsistent ``arkleg_hearing_id`` slugs for the
same physical hearing (``&``/``/`` punctuation handled differently, plus a
length truncation in one path), so ``/internal/hearings/ready``'s
``on_conflict(arkleg_hearing_id)`` upsert inserts a SECOND row. These helpers
are shared by the ingest-time guard (``api/internal.py``) and the one-time
backfill (``scripts/dedupe_hearings.py``), and are unit-testable without a
Postgres — same pattern as ``hearing_link_match``.

Fail-safe posture mirrors the platform matcher: identity is only asserted on
same jurisdiction + same date + same ``norm_for_match(title)`` AND matching
``duration_ms`` (the strongest same-recording signal). Anything ambiguous is
left alone — two visible rows beat one wrong merge.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date as date_t

from .hearing_link_match import norm_for_match


def dedupe_key(
    jurisdiction: str | None, date: date_t | None, title: str | None
) -> tuple[str, str, str] | None:
    """Grouping key for same-physical-hearing candidates.

    None when date or title is missing — an unkeyable row can never be
    detected as (or matched by) a duplicate.
    """
    if date is None or not (title or "").strip():
        return None
    return ((jurisdiction or "AR").upper(), date.isoformat(), norm_for_match(title))


@dataclass(frozen=True)
class HearingStats:
    """Per-row facts the canonical pick ranks on (loaded by the caller)."""

    id: uuid.UUID
    arkleg_hearing_id: str | None
    segment_count: int
    moment_count: int
    named_speaker_count: int
    has_platform_link: bool


def pick_canonical(rows: list[HearingStats]) -> HearingStats:
    """Deterministically pick the row that survives as canonical.

    Most transcript segments (the two rows are different transcription runs —
    keep the richer one), then most moments, then most named speakers, then a
    row that already carries the platform link, then the longer (non-truncated)
    arkleg_hearing_id, then id asc as the final total-order tiebreak.
    """
    return sorted(
        rows,
        key=lambda r: (
            -r.segment_count,
            -r.moment_count,
            -r.named_speaker_count,
            0 if r.has_platform_link else 1,
            -len(r.arkleg_hearing_id or ""),
            str(r.id),
        ),
    )[0]


def durations_prove_same_recording(durations: list[int | None]) -> bool:
    """True only when every row carries a duration and they are all equal.

    A missing duration or a mismatch means we cannot prove the rows hold the
    same recording (could be real morning/afternoon sessions) — skip.
    """
    return bool(durations) and None not in durations and len(set(durations)) == 1
