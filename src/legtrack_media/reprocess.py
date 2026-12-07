"""One-off reprocess over recent hearings — apply two transcript-quality fixes
retroactively (they are otherwise forward-only):

  --witnesses    Re-run capture_witnesses (idempotent DELETE-then-INSERT,
                 source='sliq') with the fixed agenda parser, dropping the
                 phantom bill/measure rows the old parser filed as witnesses
                 ("ISP 2025-069 by Representative Perry …"). Operator-tagged
                 witnesses (source != 'sliq') survive. Dry run COUNTS the
                 existing witness rows that look like measures (would be dropped)
                 without touching SLIQ.

  --attribution  Reset machine VOICE matches scoring BELOW VOICE_MATCH_THRESHOLD
                 back to 'unknown' — so a borderline voiceprint no longer shows a
                 confident (possibly wrong) ID; the line reads "unidentified
                 speaker" until procedure/voice confirm it at the higher bar.
                 Preserves human verdicts (manual/mixed), text-evidence
                 attributions, and voice matches AT/ABOVE the bar. Rebuilds the
                 turns cache for any hearing it changes.

Dry run by default (writes nothing, prints counts). Pass --apply to write.
Scope with --since YYYY-MM-DD (hearing date >=); defaults to 2026-06-01.

Run in the prod env (DATABASE_URL injected by Railway):
  railway run --service platform-media-api-web -- \
    uv run python -m legtrack_media.reprocess --since 2026-06-01
  railway run --service platform-media-api-web -- \
    uv run python -m legtrack_media.reprocess --since 2026-06-01 --apply
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import date as date_t
from datetime import datetime

from sqlalchemy import delete, select, update

from .config import get_settings
from .db import session_scope
from .models import Hearing, HearingWitness, TranscriptSegment
from .sliq import _MEASURE_RE
from .speakers.turns import rebuild_turns_for_hearing

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("media.reprocess")


def _looks_like_measure(name: str | None) -> bool:
    """A stored witness row whose name is actually a bill/measure (old-parser
    artifact). Mirrors the exclusion now applied at capture time."""
    return bool(name and _MEASURE_RE.search(name))


async def _hearings_since(db, since: date_t) -> list[Hearing]:
    return list(
        (
            await db.execute(
                select(Hearing)
                .where(Hearing.date.is_not(None))
                .where(Hearing.date >= since)
                .order_by(Hearing.date.asc())
            )
        )
        .scalars()
        .all()
    )


async def reprocess(
    *,
    since: date_t,
    apply: bool,
    do_witnesses: bool,
    do_attribution: bool,
) -> dict:
    settings = get_settings()
    threshold = settings.voice_match_threshold

    async with session_scope() as db:
        hearings = await _hearings_since(db, since)

    agg = {
        "since": since.isoformat(),
        "threshold": threshold,
        "apply": apply,
        "hearings_scanned": len(hearings),
        # witnesses
        "hearings_with_phantom_witnesses": 0,
        "phantom_witness_rows": 0,
        "phantom_witness_rows_deleted": 0,
        # attribution
        "hearings_with_sub_threshold_voice": 0,
        "sub_threshold_voice_segments": 0,
        "sub_threshold_voice_labels": 0,
        "attribution_reset_hearings": 0,
        "errors": 0,
    }

    for hearing in hearings:
        try:
            # ---- Witnesses ------------------------------------------------
            if do_witnesses:
                async with session_scope() as db:
                    wrows = list(
                        (
                            await db.execute(
                                select(HearingWitness).where(
                                    HearingWitness.hearing_id == hearing.id
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    # Only machine-captured ('sliq') rows that read like a bill —
                    # never an operator-tagged witness. Deleted directly (no SLIQ
                    # re-fetch needed); the deployed parser already prevents new
                    # ones, so these orphans just need clearing.
                    phantom = [
                        w
                        for w in wrows
                        if getattr(w, "source", "sliq") == "sliq"
                        and _looks_like_measure(w.name)
                    ]
                    if phantom:
                        agg["hearings_with_phantom_witnesses"] += 1
                        agg["phantom_witness_rows"] += len(phantom)
                        log.info(
                            "  %s (%s): %d phantom witness row(s) e.g. %r",
                            hearing.date,
                            hearing.id,
                            len(phantom),
                            (phantom[0].name or "")[:60],
                        )
                        if apply:
                            await db.execute(
                                delete(HearingWitness).where(
                                    HearingWitness.id.in_([w.id for w in phantom])
                                )
                            )
                            agg["phantom_witness_rows_deleted"] += len(phantom)
                            log.info("    deleted %d phantom witness row(s)", len(phantom))

            # ---- Attribution re-derive -----------------------------------
            if do_attribution:
                async with session_scope() as db:
                    sub = list(
                        (
                            await db.execute(
                                select(TranscriptSegment).where(
                                    TranscriptSegment.hearing_id == hearing.id,
                                    TranscriptSegment.source_method == "voice_match",
                                    TranscriptSegment.confidence.is_not(None),
                                    TranscriptSegment.confidence < threshold,
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    if sub:
                        labels = {s.diarization_label for s in sub if s.diarization_label}
                        agg["hearings_with_sub_threshold_voice"] += 1
                        agg["sub_threshold_voice_segments"] += len(sub)
                        agg["sub_threshold_voice_labels"] += len(labels)
                        log.info(
                            "  %s (%s): %d voice segment(s) / %d label(s) below %.2f",
                            hearing.date,
                            hearing.id,
                            len(sub),
                            len(labels),
                            threshold,
                        )
                        if apply:
                            await db.execute(
                                update(TranscriptSegment)
                                .where(
                                    TranscriptSegment.hearing_id == hearing.id,
                                    TranscriptSegment.source_method == "voice_match",
                                    TranscriptSegment.confidence.is_not(None),
                                    TranscriptSegment.confidence < threshold,
                                )
                                .values(
                                    legislator_id=None,
                                    external_speaker_id=None,
                                    confidence=None,
                                    source_method="unknown",
                                    evidence=None,
                                )
                            )
                            await rebuild_turns_for_hearing(db, hearing.id)
                            agg["attribution_reset_hearings"] += 1
        except Exception:  # noqa: BLE001
            agg["errors"] += 1
            log.exception("reprocess failed for hearing %s", hearing.id)

    return agg


def _parse_since(s: str) -> date_t:
    return datetime.strptime(s, "%Y-%m-%d").date()


async def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--since", type=_parse_since, default=_parse_since("2026-06-01"))
    ap.add_argument("--apply", action="store_true", help="Write (default: dry run)")
    ap.add_argument("--witnesses-only", action="store_true")
    ap.add_argument("--attribution-only", action="store_true")
    args = ap.parse_args()

    do_witnesses = not args.attribution_only
    do_attribution = not args.witnesses_only

    result = await reprocess(
        since=args.since,
        apply=args.apply,
        do_witnesses=do_witnesses,
        do_attribution=do_attribution,
    )
    mode = "APPLY" if args.apply else "DRY RUN"
    log.info("reprocess result: %s", result)
    print(
        f"\nREPROCESS ({mode}, since {result['since']}, threshold {result['threshold']}): "
        f"{result['hearings_scanned']} hearings scanned\n"
        f"  witnesses: {result['phantom_witness_rows']} phantom row(s) across "
        f"{result['hearings_with_phantom_witnesses']} hearing(s)"
        + (
            f" -> deleted {result['phantom_witness_rows_deleted']}"
            if args.apply
            else " (would delete)"
        )
        + "\n"
        f"  attribution: {result['sub_threshold_voice_segments']} sub-threshold voice "
        f"segment(s) / {result['sub_threshold_voice_labels']} label(s) across "
        f"{result['hearings_with_sub_threshold_voice']} hearing(s)"
        + (
            f" -> reset {result['attribution_reset_hearings']}"
            if args.apply
            else " (would reset to unidentified)"
        )
        + f"\n  errors: {result['errors']}"
    )


if __name__ == "__main__":
    asyncio.run(_main())
