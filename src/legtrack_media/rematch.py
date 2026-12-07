"""Re-match pass — retroactively apply newly-added voice profiles to the backlog.

The ingest matcher (`worker.process_one_hearing`) runs ONCE per hearing, sees only
the voice profiles that existed at ingest time, and then leaves the hearing at
`matched` forever. So when operators add centroids via cluster review, those new
profiles never improve already-ingested transcripts — the recent hearings keep
showing 0 voice-matched speakers even as the profile set grows.

This pass closes that gap. For every STILL-PENDING speaker-review label it re-runs
the matcher against the CURRENT profiles, using the per-label embeddings already
stored on the queue row (no audio re-download), and auto-resolves any label that
now matches a legislator profile at/above threshold — writing the same segment
attribution the ingest matcher would have (`legislator_id` + `confidence` +
`source_method='voice_match'`).

Safe by construction:
- Touches ONLY `status='pending'` review-queue rows. Operator-confirmed labels are
  already `resolved`/`skipped` and are never reconsidered — human work is never
  clobbered.
- Auto-resolves BOTH legislator- and external-kind matches. `transcript_segments`
  now carries an `external_speaker_id` alongside `legislator_id`, so a confirmed
  external voiceprint (witness/agency/public) propagates across the backlog the
  same way a legislator's does.
- Same matcher as ingest, plus a runner-up MARGIN gate (config REMATCH_MARGIN): a
  near-tie between two profiles is left for human review rather than guessed —
  important now that this runs UNSUPERVISED in the worker loop. It does NOT enroll
  clips or recentroid profiles (it consumes existing profiles; it adds no training
  data).
- Never overwrites human work: it skips any label a human has already touched (any
  non-'unknown' segment — e.g. an undo-of-mixed leaves a pending row whose segments
  are still 'mixed'), and the segment write itself is guarded to 'unknown' rows.
- Each auto-attribution writes a speaker_confirmations audit row (action='rematch',
  acted_by='auto-rematch') so automated writes sit in the same audit trail as human
  verdicts and are queryable/reversible.

Run (default is a no-write dry run; margin defaults to config REMATCH_MARGIN):
    python -m legtrack_media.rematch              # dry run — report only
    python -m legtrack_media.rematch --apply      # write attributions
    python -m legtrack_media.rematch --threshold 0.80 --margin 0 --apply
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import func, select, update

from .config import get_settings
from .db import session_scope
from .models import (
    SpeakerConfirmation,
    SpeakerReviewQueue,
    TranscriptSegment,
    VoiceProfile,
)
from .speakers.embeddings import coerce_vectors
from .speakers.profiles import (
    DEFAULT_SIMILARITY_THRESHOLD,
    attribution_evidence,
    best_match,
    centroid,
)
from .speakers.segment_repair import not_repair_piece

log = logging.getLogger("media.rematch")


@dataclass(frozen=True)
class RematchHit:
    """A pending label that now matches a voice profile (legislator OR external).
    Exactly one of legislator_id / external_speaker_id is set per `kind`."""

    profile_id: uuid.UUID
    kind: str
    legislator_id: uuid.UUID | None
    external_speaker_id: uuid.UUID | None
    similarity: float


def decide_rematch(
    label_embeddings: list[list[float]],
    profiles: list[tuple[uuid.UUID, list[float]]],
    profile_kinds: dict[uuid.UUID, tuple[str, uuid.UUID | None, uuid.UUID | None]],
    *,
    threshold: float | None = None,
    margin: float = 0.0,
) -> RematchHit | None:
    """Pure decision: do this label's stored embeddings now match a voice profile
    at/above threshold? Returns the hit (legislator OR external), or None.

    `profiles` is (voice_profile_id, centroid) for ALL profiles (best_match picks
    the nearest); `profile_kinds` maps voice_profile_id -> (speaker_kind,
    legislator_id, external_speaker_id). Both kinds now attribute — transcript
    segments carry an external_speaker_id column alongside legislator_id.

    `margin` is the runner-up ambiguity gate (see `best_match`): with the matcher
    now running UNSUPERVISED in the worker loop, a near-tie between two profiles
    must not be auto-guessed — it stays pending for a human.
    """
    if not label_embeddings:
        return None
    query = centroid(label_embeddings)
    match = (
        best_match(query, profiles, margin=margin)
        if threshold is None
        else best_match(query, profiles, threshold=threshold, margin=margin)
    )
    if match is None:
        return None
    # Match.legislator_id is the WINNING profile id (field named historically;
    # carries voice_profile_id after the polymorphic migration — see worker.py).
    kind, legislator_id, external_speaker_id = profile_kinds.get(
        match.legislator_id, ("", None, None)
    )
    if kind == "legislator" and legislator_id is not None:
        return RematchHit(
            profile_id=match.legislator_id, kind="legislator",
            legislator_id=legislator_id, external_speaker_id=None,
            similarity=match.similarity,
        )
    if kind == "external" and external_speaker_id is not None:
        return RematchHit(
            profile_id=match.legislator_id, kind="external",
            legislator_id=None, external_speaker_id=external_speaker_id,
            similarity=match.similarity,
        )
    return None


async def _load_profiles(
    db,
) -> tuple[
    list[tuple[uuid.UUID, list[float]]],
    dict[uuid.UUID, tuple[str, uuid.UUID | None, uuid.UUID | None]],
]:
    # Same trust filter as the ingest matcher (worker.load_profiles): a quarantined
    # profile is a proven wrong identity and must never auto-attribute, and with
    # voice_require_verified_profiles on, an unchecked profile must not either.
    stmt = select(
        VoiceProfile.id,
        VoiceProfile.centroid,
        VoiceProfile.speaker_kind,
        VoiceProfile.legislator_id,
        VoiceProfile.external_speaker_id,
    ).where(VoiceProfile.quarantined_at.is_(None))
    if get_settings().voice_require_verified_profiles:
        stmt = stmt.where(VoiceProfile.identity_verified_at.isnot(None))
    rows = (await db.execute(stmt)).all()
    profiles = [(r[0], list(r[1])) for r in rows]
    kinds = {r[0]: (r[2], r[3], r[4]) for r in rows}
    return profiles, kinds


async def rematch_pending(
    *, dry_run: bool = True, threshold: float | None = None, margin: float | None = None
) -> dict:
    """Re-match every pending review label against the current profiles. Returns a
    stats dict. With dry_run=True (default) it writes nothing — only reports.

    `margin` is the runner-up ambiguity gate (see `best_match`); None resolves to
    config REMATCH_MARGIN. `threshold` None resolves to config VOICE_MATCH_THRESHOLD
    so the unsupervised sweep uses the SAME (raised) bar as ingest. The apply path
    skips any human-touched (contested) label and writes a 'rematch' audit row per
    attribution.
    """
    _settings = get_settings()
    if margin is None:
        margin = _settings.rematch_margin
    if threshold is None:
        threshold = _settings.voice_match_threshold
    async with session_scope() as db:
        profiles, kinds = await _load_profiles(db)
    if not profiles:
        log.warning("no voice profiles loaded — nothing to re-match against")
        return {"profiles": 0, "pending": 0, "resolved": 0}

    async with session_scope() as db:
        pending = list(
            (
                await db.execute(
                    select(SpeakerReviewQueue).where(SpeakerReviewQueue.status == "pending")
                )
            ).scalars().all()
        )

    no_embeddings = 0
    hits: list[tuple[SpeakerReviewQueue, RematchHit]] = []
    for item in pending:
        embs = coerce_vectors(item.embeddings)
        if not embs:
            no_embeddings += 1  # legacy/malformed embeddings — skip (no crash)
            continue
        # Honor the operator's negative filter ('No' button): never auto-attribute
        # a label to a profile the human explicitly rejected for it.
        rejected = {str(r) for r in (item.rejected_profile_ids or [])}
        item_profiles = (
            [(pid, c) for (pid, c) in profiles if str(pid) not in rejected]
            if rejected
            else profiles
        )
        hit = decide_rematch(embs, item_profiles, kinds, threshold=threshold, margin=margin)
        if hit is not None:
            hits.append((item, hit))

    # --- Dry run: a cheap (separate-transaction) estimate of how many labels
    # would attribute vs. are CONTESTED (a human already touched any segment).
    # Authoritative protection happens per-item under row locks in the apply
    # path below — this is reporting only.
    if dry_run:
        attributable: list[tuple[SpeakerReviewQueue, RematchHit]] = []
        contested = 0
        if hits:
            async with session_scope() as db:
                for item, hit in hits:
                    touched = (
                        await db.execute(
                            select(func.count())
                            .select_from(TranscriptSegment)
                            .where(TranscriptSegment.hearing_id == item.hearing_id)
                            .where(TranscriptSegment.diarization_label == item.diarization_label)
                            .where(TranscriptSegment.source_method != "unknown")
                        )
                    ).scalar_one()
                    if touched:
                        contested += 1
                    else:
                        attributable.append((item, hit))
        by_hearing: dict[uuid.UUID, int] = defaultdict(int)
        for item, _ in attributable:
            by_hearing[item.hearing_id] += 1
        log.info(
            "re-match DRY RUN: profiles=%d pending=%d no_embeddings=%d margin=%.3f "
            "would_resolve=%d contested=%d across %d hearing(s) — no writes",
            len(profiles), len(pending), no_embeddings, margin,
            len(attributable), contested, len(by_hearing),
        )
        return {
            "profiles": len(profiles),
            "pending": len(pending),
            "no_embeddings": no_embeddings,
            "would_resolve": len(attributable),
            "contested": contested,
            "hearings_touched": len(by_hearing),
        }

    # TAL-37: with V1_WRITE_NAMES off, v1 never writes a name, so the trickle
    # re-match resolves nothing. The worker refreshes candidates instead, and the
    # admin per-item rematch still re-scores suggestions.
    if not getattr(_settings, "v1_write_names", False):
        log.info(
            "re-match: V1_WRITE_NAMES off, %d hit(s) left pending as suggestions, no writes",
            len(hits),
        )
        return {
            "profiles": len(profiles),
            "pending": len(pending),
            "no_embeddings": no_embeddings,
            "resolved": 0,
            "skipped": 0,
            "hits": len(hits),
            "hearings_touched": 0,
            "v1_write_names": False,
        }

    # --- Apply: each label resolves in its OWN transaction (one failure never
    # rolls back the batch), and re-checks everything under row locks so a human
    # action racing the snapshot above can never be overwritten or co-mingled:
    #   1. lock the label's segments — require they are ALL still 'unknown'
    #      (a partial split/mark-mixed that committed in the gap → skip);
    #   2. lock the queue row — require it's still 'pending' AND this profile
    #      hasn't just been rejected ('No' button in the gap);
    #   3. only then attribute, resolve, and audit — atomically.
    effective_threshold = (
        threshold if threshold is not None else DEFAULT_SIMILARITY_THRESHOLD
    )
    resolved = 0
    skipped = 0
    by_hearing = defaultdict(int)
    for item, hit in hits:
        try:
            async with session_scope() as db:
                # 1. Lock + verify the whole label is unattributed. Locking the
                #    segment rows blocks a concurrent human write until we commit.
                seg_methods = (
                    await db.execute(
                        select(TranscriptSegment.source_method)
                        .where(TranscriptSegment.hearing_id == item.hearing_id)
                        .where(TranscriptSegment.diarization_label == item.diarization_label)
                        .with_for_update()
                    )
                ).scalars().all()
                if not seg_methods or any(sm != "unknown" for sm in seg_methods):
                    skipped += 1
                    continue

                # 2. Lock + re-check the queue row against in-gap human actions.
                row = (
                    await db.execute(
                        select(SpeakerReviewQueue)
                        .where(SpeakerReviewQueue.id == item.id)
                        .with_for_update()
                    )
                ).scalar_one_or_none()
                if row is None or row.status != "pending":
                    skipped += 1
                    continue
                if str(hit.profile_id) in {str(r) for r in (row.rejected_profile_ids or [])}:
                    skipped += 1  # human clicked 'No' on this profile in the gap
                    continue

                # 3. Attribute the whole (now-locked, all-'unknown') label.
                await db.execute(
                    update(TranscriptSegment)
                    .where(
                        TranscriptSegment.hearing_id == item.hearing_id,
                        TranscriptSegment.diarization_label == item.diarization_label,
                        TranscriptSegment.source_method == "unknown",
                        not_repair_piece(),  # moved pieces never get a name by voice
                    )
                    .values(
                        legislator_id=hit.legislator_id,
                        external_speaker_id=hit.external_speaker_id,
                        confidence=float(hit.similarity),
                        source_method="voice_match",
                        evidence=attribution_evidence(hit.profile_id, hit.similarity),
                    )
                )
                qres = await db.execute(
                    update(SpeakerReviewQueue)
                    .where(
                        SpeakerReviewQueue.id == item.id,
                        SpeakerReviewQueue.status == "pending",
                    )
                    .values(
                        status="resolved",
                        resolved_at=func.now(),
                        resolved_by="auto-rematch",
                        resolution={
                            "method": "rematch",
                            "voice_profile_id": str(hit.profile_id),
                            "kind": hit.kind,
                            "legislator_id": str(hit.legislator_id) if hit.legislator_id else None,
                            "external_speaker_id": (
                                str(hit.external_speaker_id) if hit.external_speaker_id else None
                            ),
                            "similarity": round(hit.similarity, 4),
                        },
                    )
                )
                if qres.rowcount != 1:
                    # Unreachable while we hold the row lock — but if it ever is,
                    # roll the whole item back rather than audit a non-transition.
                    raise RuntimeError(f"queue row {item.id} not resolved under lock")
                # Audit row — gated on the queue actually transitioning to resolved
                # so the trail never claims a rematch that didn't happen.
                await db.execute(
                    SpeakerConfirmation.__table__.insert().values(
                        hearing_id=item.hearing_id,
                        diarization_label=item.diarization_label,
                        action="rematch",
                        legislator_id=hit.legislator_id,
                        acted_by="auto-rematch",
                        detail={
                            "voice_profile_id": str(hit.profile_id),
                            "kind": hit.kind,
                            "external_speaker_id": (
                                str(hit.external_speaker_id) if hit.external_speaker_id else None
                            ),
                            "similarity": round(hit.similarity, 4),
                            "threshold": effective_threshold,
                            "margin": margin,
                        },
                    )
                )
                resolved += 1
                by_hearing[item.hearing_id] += 1
        except Exception:
            # One bad item (deadlock, transient DB error) must not abort the pass.
            log.exception("  re-match apply failed for item %s (non-fatal)", item.id)
            skipped += 1

    log.info(
        "re-match applied: resolved=%d skipped=%d across %d hearing(s)",
        resolved, skipped, len(by_hearing),
    )
    return {
        "profiles": len(profiles),
        "pending": len(pending),
        "no_embeddings": no_embeddings,
        "resolved": resolved,
        "skipped": skipped,
        "hearings_touched": len(by_hearing),
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Re-match pending speaker labels against current voice profiles."
    )
    parser.add_argument(
        "--apply", action="store_true", help="Write attributions (default: dry run, no writes)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the similarity threshold (default: the ingest matcher's default)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=None,
        help="Runner-up ambiguity gate (default: config REMATCH_MARGIN; 0 disables)",
    )
    args = parser.parse_args()
    stats = asyncio.run(
        rematch_pending(dry_run=not args.apply, threshold=args.threshold, margin=args.margin)
    )
    print("RESULT:", stats)


if __name__ == "__main__":
    main()
