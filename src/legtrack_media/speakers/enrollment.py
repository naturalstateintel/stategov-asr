"""Confirm-time enrollment loop.

When an operator resolves a `speaker_review_queue` item to an identity
(via /admin/review/approve, /correct, or /review/bulk-correct), this
module:

1. Resolves the identity to a `voice_profiles.id` — creating the row
   if no profile exists for that legislator or external speaker yet.
2. Pulls the per-clip embeddings the worker preserved on the queue row
   (or re-extracts from `clip_url` for legacy rows where
   `embeddings IS NULL`).
3. Inserts one `voice_enrollment_clips` row per embedding, FK'd to
   `voice_profiles.id`.
4. Recomputes the profile's centroid from *all* enrollment clips (not
   just this batch) and updates the row.

Polymorphic — works for both legislators and external speakers
(alembic 0006). The audit log stores `voice_profile_id` so /undo can
find the right profile to roll back.

Historical: the v1 ancestor was `profile_db.update_profile_from_correction`
in stateleg-api/speaker_pipeline. The v2 admin endpoints were shipped
without it (worker.py prior to 0005 dropped embeddings; admin.py prior
to this didn't touch voice_profiles at all). That gap is what kept
voice_enrollment_clips empty in production through 2026-05-20.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import SpeakerReviewQueue, VoiceEnrollmentClip, VoiceProfile
from .embeddings import coerce_vectors, extract_speaker_embeddings_from_url
from .profiles import centroid, cosine


def single_voice_core(
    embeddings: list[list[float]], *, min_coherence: float
) -> tuple[list[list[float]], list[list[float]], float]:
    """Split a candidate enrollment into (kept, rejected, coherence).

    An enrollment clip is supposed to be ONE person. Jeff Wardlaw's profile was a
    single 293-second diarization span whose two embeddings agreed at +0.212 —
    several voices in one clip — and it poisoned every comparison involving him
    until it was found by hand months later. Genuine same-speaker agreement on
    this corpus averages +0.752.

    So: find the medoid (the embedding most typical of the rest) and drop anything
    that disagrees with it beyond ``min_coherence``. A clean enrollment loses
    nothing. A blob loses the intruders. With fewer than 3 embeddings there is no
    majority to appeal to, so the pair is accepted or rejected as a unit on its own
    agreement.

    Returns the surviving embeddings, the rejected ones, and the coherence of what
    survived (1.0 for a single embedding, which is unfalsifiable by this test).
    """
    if len(embeddings) < 2:
        return list(embeddings), [], 1.0

    def mean_pairwise(vs: list[list[float]]) -> float:
        pairs = [
            cosine(vs[i], vs[j])
            for i in range(len(vs))
            for j in range(i + 1, len(vs))
        ]
        return sum(pairs) / len(pairs) if pairs else 1.0

    if len(embeddings) == 2:
        c = cosine(embeddings[0], embeddings[1])
        return (list(embeddings), [], c) if c >= min_coherence else ([], list(embeddings), c)

    sims = [
        sum(cosine(e, o) for j, o in enumerate(embeddings) if j != i) / (len(embeddings) - 1)
        for i, e in enumerate(embeddings)
    ]
    medoid = embeddings[max(range(len(embeddings)), key=lambda i: sims[i])]
    kept = [e for e in embeddings if cosine(e, medoid) >= min_coherence]
    rejected = [e for e in embeddings if cosine(e, medoid) < min_coherence]
    if len(kept) < 2:
        # Nothing coheres with anything: this is not one speaker's voice.
        return [], list(embeddings), mean_pairwise(embeddings)
    return kept, rejected, mean_pairwise(kept)


def clip_spans(
    n: int, start_ms: int | None, end_ms: int | None
) -> list[tuple[int, int]]:
    """Per-embedding time ranges across one queue item's clip window.

    The old code stamped EVERY embedding from an item with the item's full range,
    so Wardlaw's two embeddings both claimed 140070-433140ms and per-clip time
    provenance was worthless (his 293-second blob looked like two 293-second
    clips). Subdividing the window evenly is still an approximation — the exact
    span of each embedding is not recorded upstream — but the ranges are ordered,
    non-overlapping, and sum to the real window, which is enough to audit a
    profile and to spot a suspiciously long clip.
    """
    s = int(start_ms or 0)
    e = int(end_ms or 0)
    if n <= 1 or e <= s:
        return [(s, e)] * max(n, 0)
    step = (e - s) / n
    return [(int(s + i * step), int(s + (i + 1) * step)) for i in range(n)]

logger = logging.getLogger(__name__)


async def recompute_centroid(
    db: AsyncSession,
    voice_profile_id: uuid.UUID,
    *,
    delete_if_empty: bool = True,
) -> int | None:
    """Rebuild one profile's centroid from its enrollment clips.

    Clips are the immutable source of truth; the centroid is a deterministic
    pure function of them. This is the single choke point for that recompute —
    it replaces the identical block that was copy-pasted across enroll, override
    cleanup, rollback, and admin.assign_segments.

    Reads every clip for the profile, coerces defensively (drops malformed rows),
    and writes the fresh centroid + sample_count. Returns the new sample_count.
    When no usable clips remain: with `delete_if_empty` (override / rollback) the
    profile row is deleted and None is returned; otherwise the centroid is reset
    to empty and 0 is returned.
    """
    rows = (
        await db.execute(
            select(VoiceEnrollmentClip.embedding).where(
                VoiceEnrollmentClip.voice_profile_id == voice_profile_id
            )
        )
    ).scalars().all()
    clips = coerce_vectors([list(c) for c in rows])
    if not clips:
        if delete_if_empty:
            await db.execute(
                delete(VoiceProfile).where(VoiceProfile.id == voice_profile_id)
            )
            logger.info(
                "recompute_centroid: profile %s has no usable clips; row deleted",
                voice_profile_id,
            )
            return None
        await db.execute(
            VoiceProfile.__table__.update()
            .where(VoiceProfile.id == voice_profile_id)
            .values(centroid=[], sample_count=0, last_updated=func.now())
        )
        return 0
    await db.execute(
        VoiceProfile.__table__.update()
        .where(VoiceProfile.id == voice_profile_id)
        .values(
            centroid=centroid(clips),
            sample_count=len(clips),
            last_updated=func.now(),
        )
    )
    return len(clips)


async def resolve_or_create_profile(
    db: AsyncSession,
    *,
    legislator_id: uuid.UUID | None = None,
    external_speaker_id: uuid.UUID | None = None,
) -> uuid.UUID:
    """Find (or create) a voice_profiles row for the given identity.

    Exactly one of `legislator_id` / `external_speaker_id` must be set —
    enforced by both the call shape and the DB CHECK constraint.

    Returns the voice_profile_id. The row is created with an empty
    centroid + sample_count=0 if absent; subsequent enroll calls fill
    it in.
    """
    if (legislator_id is None) == (external_speaker_id is None):
        raise ValueError(
            "resolve_or_create_profile: exactly one of legislator_id / "
            "external_speaker_id required"
        )
    speaker_kind = "legislator" if legislator_id is not None else "external"

    if legislator_id is not None:
        existing = (
            await db.execute(
                select(VoiceProfile.id).where(
                    VoiceProfile.legislator_id == legislator_id
                )
            )
        ).scalar_one_or_none()
    else:
        existing = (
            await db.execute(
                select(VoiceProfile.id).where(
                    VoiceProfile.external_speaker_id == external_speaker_id
                )
            )
        ).scalar_one_or_none()

    if existing is not None:
        return existing

    new_id = uuid.uuid4()
    await db.execute(
        VoiceProfile.__table__.insert().values(
            id=new_id,
            speaker_kind=speaker_kind,
            legislator_id=legislator_id,
            external_speaker_id=external_speaker_id,
            centroid=[],
            sample_count=0,
            last_updated=func.now(),
        )
    )
    logger.info(
        "enrollment: created voice_profile %s for kind=%s id=%s",
        new_id, speaker_kind, legislator_id or external_speaker_id,
    )
    return new_id


async def enroll_and_recentroid(
    db: AsyncSession,
    *,
    item: SpeakerReviewQueue,
    legislator_id: uuid.UUID | None = None,
    external_speaker_id: uuid.UUID | None = None,
    acted_by: str,
) -> tuple[uuid.UUID, int]:
    """Run the full enrollment loop for one resolved review-queue item.

    Returns `(voice_profile_id, clips_inserted)`. clips_inserted is 0 if
    nothing usable could be extracted — caller should not treat that as
    an error; the resolution still gets logged and the queue item still
    moves to resolved, just without a centroid bump.

    Caller is responsible for committing the audit log entry with the
    returned `voice_profile_id` so /undo can roll the right profile back.
    """
    voice_profile_id = await resolve_or_create_profile(
        db,
        legislator_id=legislator_id,
        external_speaker_id=external_speaker_id,
    )

    embeddings = coerce_vectors(item.embeddings)
    if not embeddings:
        embeddings = coerce_vectors(await _reextract_embeddings(item))

    if not embeddings:
        logger.warning(
            "enrollment: no embeddings available for item=%d label=%s; "
            "skipping centroid update",
            item.id, item.diarization_label,
        )
        return voice_profile_id, 0

    # SINGLE-VOICE GATE. Never let a multi-voice span become a voiceprint; that is
    # exactly how the Wardlaw profile was poisoned (+0.212 internal agreement).
    min_coh = get_settings().enrollment_min_coherence
    embeddings, rejected, coherence = single_voice_core(
        embeddings, min_coherence=min_coh
    )
    if rejected:
        logger.warning(
            "enrollment: dropped %d of %d embeddings from item=%d label=%s as a "
            "different voice (surviving coherence %.3f, floor %.2f)",
            len(rejected), len(rejected) + len(embeddings), item.id,
            item.diarization_label, coherence, min_coh,
        )
    if not embeddings:
        # Refuse rather than enrol a blob. The queue item still resolves — the
        # human's naming decision stands for the transcript — but the voiceprint
        # is left untouched instead of being corrupted.
        logger.error(
            "enrollment: REFUSED item=%d label=%s — candidate holds more than one "
            "voice (coherence %.3f < %.2f); profile %s left unchanged",
            item.id, item.diarization_label, coherence, min_coh, voice_profile_id,
        )
        return voice_profile_id, 0

    spans = clip_spans(len(embeddings), item.clip_start_ms, item.clip_end_ms)
    rows = [
        {
            "voice_profile_id": voice_profile_id,
            "hearing_id": item.hearing_id,
            "segment_idx": idx,
            "start_ms": spans[idx][0],
            "end_ms": spans[idx][1],
            "embedding": emb,
            "confirmed_by": acted_by,
        }
        for idx, emb in enumerate(embeddings)
    ]
    await db.execute(VoiceEnrollmentClip.__table__.insert(), rows)

    # Recompute centroid from *all* clips for this profile — including the ones
    # just inserted in this transaction. delete_if_empty=False: we always have
    # at least the clips above, and the enroll path never deletes a profile.
    sample_count = await recompute_centroid(
        db, voice_profile_id, delete_if_empty=False
    )

    logger.info(
        "enrollment: voice_profile=%s +%d clips → sample_count=%s",
        voice_profile_id, len(rows), sample_count,
    )
    return voice_profile_id, len(rows)


async def cleanup_prior_clips_for_segments(
    db: AsyncSession,
    *,
    hearing_id: uuid.UUID,
    segments: list[tuple[int, int]],
) -> int:
    """Override-time cleanup.

    Before re-attributing a transcript segment that was previously
    enrolled against some identity, delete the corresponding
    voice_enrollment_clips and recompute the affected profile's
    centroid. Without this, the OLD profile keeps the now-orphaned
    clips and stays poisoned.

    `segments` is a list of `(start_ms, end_ms)` tuples. Matching is by
    (hearing_id, start_ms, end_ms) — that's the tuple
    `enroll_and_recentroid` keys every clip on.

    Returns the number of clips deleted.
    """
    if not segments:
        return 0

    affected_profile_ids: set[uuid.UUID] = set()
    total_deleted = 0
    for start_ms, end_ms in segments:
        # Look up clips with this exact (hearing, start, end) before deleting
        # so we know which profiles to recompute.
        rows = (
            await db.execute(
                select(VoiceEnrollmentClip.voice_profile_id).where(
                    VoiceEnrollmentClip.hearing_id == hearing_id,
                    VoiceEnrollmentClip.start_ms == start_ms,
                    VoiceEnrollmentClip.end_ms == end_ms,
                )
            )
        ).scalars().all()
        if not rows:
            continue
        affected_profile_ids.update(rows)
        result = await db.execute(
            delete(VoiceEnrollmentClip).where(
                VoiceEnrollmentClip.hearing_id == hearing_id,
                VoiceEnrollmentClip.start_ms == start_ms,
                VoiceEnrollmentClip.end_ms == end_ms,
            )
        )
        total_deleted += result.rowcount or 0

    # Recompute every affected profile (or drop it if it has no clips left).
    for vp_id in affected_profile_ids:
        await recompute_centroid(db, vp_id, delete_if_empty=True)

    return total_deleted


async def rollback_enrollment(
    db: AsyncSession,
    *,
    item: SpeakerReviewQueue,
    voice_profile_id: uuid.UUID,
) -> int:
    """Undo a prior enrollment: delete the voice_enrollment_clips
    inserted for this queue item and recompute the profile's centroid.

    Matches on (voice_profile_id, hearing_id, clip_start_ms, clip_end_ms)
    — the tuple `enroll_and_recentroid` uses for every clip from a single
    resolution. Returns the number of clips deleted.

    If the profile has zero clips after deletion, the row is removed
    (so an over-eager-then-undone profile doesn't sit with an empty
    centroid forever).
    """
    start_ms = item.clip_start_ms or 0
    end_ms = item.clip_end_ms or 0
    result = await db.execute(
        delete(VoiceEnrollmentClip).where(
            VoiceEnrollmentClip.voice_profile_id == voice_profile_id,
            VoiceEnrollmentClip.hearing_id == item.hearing_id,
            VoiceEnrollmentClip.start_ms == start_ms,
            VoiceEnrollmentClip.end_ms == end_ms,
        )
    )
    removed = result.rowcount or 0

    sample_count = await recompute_centroid(
        db, voice_profile_id, delete_if_empty=True
    )
    if sample_count is None:
        logger.info(
            "enrollment: rollback removed last clips for voice_profile=%s; row deleted",
            voice_profile_id,
        )
    else:
        logger.info(
            "enrollment: rollback voice_profile=%s -%d clips → sample_count=%d",
            voice_profile_id, removed, sample_count,
        )
    return removed


async def _reextract_embeddings(item: SpeakerReviewQueue) -> list[list[float]]:
    """Fallback for legacy queue rows (embeddings IS NULL).

    Downloads `clip_url` and runs ECAPA on the queue item's
    `[clip_start_ms, clip_end_ms]` range. Slow — typically 5-30s per
    call because the full hearing audio gets pulled. Used only for the
    ~604 pre-0005 rows; new worker enqueues persist embeddings inline.
    """
    if not item.clip_url or item.clip_start_ms is None or item.clip_end_ms is None:
        return []
    segments = [
        {
            "speaker": item.diarization_label,
            "start_ms": int(item.clip_start_ms),
            "end_ms": int(item.clip_end_ms),
        }
    ]
    try:
        by_label = await asyncio.to_thread(
            extract_speaker_embeddings_from_url, item.clip_url, segments
        )
    except Exception:  # noqa: BLE001
        logger.exception("enrollment: re-extract failed for item=%d", item.id)
        return []
    return by_label.get(item.diarization_label, [])
