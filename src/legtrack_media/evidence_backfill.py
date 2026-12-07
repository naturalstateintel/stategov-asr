"""Retroactive text-evidence backfill over the EXISTING pending backlog.

The evidence layer (self-intro + chair-recognition) runs on new hearings as they
process. This re-runs it over already-processed hearings that still have pending
review-queue rows, so the backlog gets the same suggestions, with no
re-transcribe and no voice re-match.

Modes (mirror settings.evidence_pass_mode):
  measure  read-only; aggregate + print how many pending labels the evidence
           layer would name across the backlog. Writes NOTHING.
  shadow   compute + persist per-hearing telemetry to post_processing_flags.
  live     inject SUGGEST candidates into the existing pending queue rows
           (only after the read-side render changes ship, else they won't show).

Run:  python -m legtrack_media.evidence_backfill --mode measure [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .db import session_scope
from .entity_correction import load_lexicon
from .models import Hearing, HearingWitness, SpeakerReviewQueue, TranscriptSegment
from .platform import get_committee_members, get_legislators
from .speakers.evidence import run_evidence_pass

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("media.evidence_backfill")


async def _load_segments(db: AsyncSession, hearing_id) -> list[TranscriptSegment]:
    return list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing_id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars()
    )


async def _roster(db: AsyncSession, hearing: Hearing) -> list[dict]:
    if hearing.committee_id_ext:
        members = await get_committee_members(hearing.committee_id_ext)
        roster = [
            {"id": m.get("legislator_id"), "full_name": m.get("full_name")}
            for m in members
            if m.get("legislator_id") and m.get("full_name")
        ]
        if roster:
            return roster
    return await get_legislators(getattr(hearing, "jurisdiction", None))


async def backfill(mode: str = "measure", limit: int | None = None) -> dict:
    """Run the evidence pass over hearings with pending review-queue rows."""
    async with session_scope() as db:
        rows = (
            await db.execute(
                select(SpeakerReviewQueue.hearing_id)
                .where(SpeakerReviewQueue.status == "pending")
                .group_by(SpeakerReviewQueue.hearing_id)
            )
        ).all()
    hearing_ids = [r[0] for r in rows]
    if limit:
        hearing_ids = hearing_ids[:limit]

    agg = {
        "mode": mode,
        "hearings": 0,
        "pending_labels": 0,
        "empty_candidate_labels": 0,
        "suggest": 0,
        "suggest_self_intro": 0,
        "suggest_chair_recognition": 0,
        "rescued_empty": 0,
        "injected": 0,
        "errors": 0,
    }
    lexicon = load_lexicon()

    for hid in hearing_ids:
        try:
            async with session_scope() as db:
                hearing = await db.get(Hearing, hid)
                if hearing is None:
                    continue
                pending = (
                    await db.execute(
                        select(SpeakerReviewQueue).where(
                            SpeakerReviewQueue.hearing_id == hid,
                            SpeakerReviewQueue.status == "pending",
                        )
                    )
                ).scalars().all()
                pending_labels = {p.diarization_label for p in pending if p.diarization_label}
                empty_labels = {
                    p.diarization_label
                    for p in pending
                    if p.diarization_label and not p.candidates
                }
                segments = await _load_segments(db, hid)
                roster = await _roster(db, hearing)
                witnesses = [
                    {"name": w.name, "org": w.org, "title": w.title}
                    for w in (
                        await db.execute(
                            select(HearingWitness).where(HearingWitness.hearing_id == hid)
                        )
                    ).scalars()
                ]
                stats = await run_evidence_pass(
                    hearing, db,
                    segments=segments,
                    pending_labels=pending_labels,
                    legislators=roster,
                    witnesses=witnesses,
                    lexicon=lexicon,
                    mode=mode,
                )
                if mode in ("shadow", "live"):
                    flags = dict(hearing.post_processing_flags or {})
                    flags["evidence_backfill"] = stats
                    hearing.post_processing_flags = flags
                # measure: no changes were made; the commit on exit is a no-op.

            agg["hearings"] += 1
            agg["pending_labels"] += len(pending_labels)
            agg["empty_candidate_labels"] += len(empty_labels)
            agg["suggest"] += stats.get("suggest", 0)
            agg["suggest_self_intro"] += stats.get("suggest_self_intro", 0)
            agg["suggest_chair_recognition"] += stats.get("suggest_chair_recognition", 0)
            agg["rescued_empty"] += len(set(stats.get("suggest_labels", [])) & empty_labels)
            agg["injected"] += stats.get("injected", 0)
        except Exception:  # noqa: BLE001
            agg["errors"] += 1
            log.exception("evidence backfill failed for hearing %s", hid)

    return agg


async def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["measure", "shadow", "live"], default="measure")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    # 'live' is gated on the same readiness as the worker pass.
    if args.mode == "live" and get_settings().evidence_pass_mode != "live":
        log.warning("evidence_pass_mode != 'live'; running backfill live anyway by explicit flag")
    result = await backfill(mode=args.mode, limit=args.limit)
    log.info("evidence backfill result: %s", result)
    pct = (
        round(100 * result["suggest"] / result["pending_labels"], 1)
        if result["pending_labels"]
        else 0.0
    )
    print(
        f"\nBACKFILL ({result['mode']}): {result['hearings']} hearings, "
        f"{result['pending_labels']} pending labels -> {result['suggest']} would get an "
        f"evidence suggestion ({pct}%): {result['suggest_chair_recognition']} legislators "
        f"(chair-recognition) + {result['suggest_self_intro']} externals (self-intro); "
        f"injected={result['injected']}, errors={result['errors']}"
    )


if __name__ == "__main__":
    asyncio.run(_main())
