"""Speaker TURNS — a derived, rebuildable readability layer over raw utterances.

`transcript_segments` stay 1:1 with AssemblyAI utterances (the atomic, immutable
unit every endpoint joins on). This groups consecutive utterances by the SAME
speaker into reader-sized paragraphs so the transcript isn't a wall of tiny
fragments (or one 40-minute blob).

`group_into_turns` is pure (no DB) and is the single source of the grouping
rules. `rebuild_turns_for_hearing` persists the result into `transcript_turns`
(a cache) and stamps `transcript_segments.turn_id` — delete-and-recompute, the
same idempotent pattern as `enrollment.recompute_centroid`.

Boundary rules — a new turn starts when, vs. the current turn, the utterance:
  - has a different diarization_label, legislator_id, or source_method
    (NEVER merge across source_method, so 'unknown'/'mixed' honesty is kept), or
  - follows a silence gap longer than GAP_MS, or
  - would push the turn past MAX_TURN_CHARS or MAX_TURN_MS (split at the
    utterance boundary so timing/idx stay intact).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Iterable

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import TranscriptSegment, TranscriptTurn

GAP_MS = 2500
MAX_TURN_CHARS = 1500
MAX_TURN_MS = 90_000


@dataclass
class Turn:
    turn_index: int
    diarization_label: str | None
    legislator_id: uuid.UUID | None
    external_speaker_id: uuid.UUID | None
    source_method: str
    start_ms: int
    end_ms: int
    text: str
    seg_start_idx: int
    seg_end_idx: int
    utterance_count: int

    def row(self, hearing_id: uuid.UUID) -> dict[str, Any]:
        """Shape an insert dict for `transcript_turns` (sans the FK turn_id link,
        which is stamped onto segments after the row gets its id)."""
        return {
            "hearing_id": hearing_id,
            "turn_index": self.turn_index,
            "diarization_label": self.diarization_label,
            "legislator_id": self.legislator_id,
            "external_speaker_id": self.external_speaker_id,
            "source_method": self.source_method,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "seg_start_idx": self.seg_start_idx,
            "seg_end_idx": self.seg_end_idx,
            "utterance_count": self.utterance_count,
        }


def _attr(seg: Any, name: str, default: Any = None) -> Any:
    """Read from an ORM object or a plain dict (lets tests pass dicts)."""
    if isinstance(seg, dict):
        return seg.get(name, default)
    return getattr(seg, name, default)


def group_into_turns(segments: Iterable[Any]) -> list[Turn]:
    """Group idx-ordered utterances into speaker turns. Pure — no DB.

    Accepts ORM `TranscriptSegment`s or dicts with the same fields. Segments
    are sorted by `idx` defensively. Empty input -> []."""
    segs = sorted(segments, key=lambda s: _attr(s, "idx", 0))
    turns: list[Turn] = []
    cur: Turn | None = None

    for s in segs:
        idx = _attr(s, "idx", 0)
        start = int(_attr(s, "start_ms", 0) or 0)
        end = int(_attr(s, "end_ms", 0) or 0)
        text = (_attr(s, "text", "") or "").strip()
        label = _attr(s, "diarization_label")
        leg = _attr(s, "legislator_id")
        ext = _attr(s, "external_speaker_id")
        method = _attr(s, "source_method", "unknown") or "unknown"

        same_speaker = (
            cur is not None
            and cur.diarization_label == label
            and cur.legislator_id == leg
            and cur.external_speaker_id == ext
            and cur.source_method == method
        )
        within_gap = cur is not None and (start - cur.end_ms) <= GAP_MS
        within_size = cur is not None and (
            len(cur.text) + 1 + len(text) <= MAX_TURN_CHARS
            and (end - cur.start_ms) <= MAX_TURN_MS
        )

        if cur is not None and same_speaker and within_gap and within_size:
            cur.text = f"{cur.text} {text}".strip() if cur.text else text
            cur.end_ms = end
            cur.seg_end_idx = idx
            cur.utterance_count += 1
        else:
            cur = Turn(
                turn_index=len(turns),
                diarization_label=label,
                legislator_id=leg,
                external_speaker_id=ext,
                source_method=method,
                start_ms=start,
                end_ms=end,
                text=text,
                seg_start_idx=idx,
                seg_end_idx=idx,
                utterance_count=1,
            )
            turns.append(cur)

    return turns


async def rebuild_turns_for_hearing(
    db: AsyncSession, hearing_id: uuid.UUID
) -> int:
    """Recompute the turn cache for one hearing (delete-and-recompute).

    Loads the hearing's segments, groups them, replaces `transcript_turns` for
    the hearing, and stamps each segment's `turn_id`. Returns the turn count.
    Idempotent — safe to re-run after a re-match or a human correction.
    """
    segments = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing_id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars().all()
    )
    # Clear the old cache + links first so a re-run never leaves stale turns.
    await db.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.hearing_id == hearing_id)
        .values(turn_id=None)
    )
    await db.execute(
        delete(TranscriptTurn).where(TranscriptTurn.hearing_id == hearing_id)
    )
    if not segments:
        return 0

    turns = group_into_turns(segments)
    for turn in turns:
        result = await db.execute(
            TranscriptTurn.__table__.insert()
            .values(**turn.row(hearing_id))
            .returning(TranscriptTurn.id)
        )
        turn_id = result.scalar_one()
        await db.execute(
            update(TranscriptSegment)
            .where(
                TranscriptSegment.hearing_id == hearing_id,
                TranscriptSegment.idx >= turn.seg_start_idx,
                TranscriptSegment.idx <= turn.seg_end_idx,
            )
            .values(turn_id=turn_id)
        )
    return len(turns)
