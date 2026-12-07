"""Admin endpoints — speaker review queue + saturation dashboard.

Clerk-admin gated via require_admin. Reads platform-api for legislator
name hydration (cached in legtrack_media.platform).
"""

from __future__ import annotations

import asyncio
import functools
import logging
import uuid
from datetime import date as date_t
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import require_admin
from ..db import get_session, session_scope
from ..dedup import content_duration_ms_for, stored_dedup
from ..models import (
    ExternalSpeaker,
    Hearing,
    HearingMoment,
    HearingWitness,
    SpeakerConfirmation,
    SpeakerReviewQueue,
    TranscriptSegment,
    VoiceEnrollmentClip,
    VoiceProfile,
)
from ..platform import (
    affiliation_label,
    arkleg_photo_url,
    get_legislators_by_id,
    role_label,
    search_legislators,
)
from ..speakers.clustering import (
    ClusterMember,
    DEFAULT_CLUSTER_THRESHOLD,
    cluster_members,
    per_item_centroid,
)
from ..rematch import _load_profiles as load_all_profiles
from ..speakers.embeddings import coerce_vectors, extract_speaker_embeddings_from_url
from ..speakers.profiles import centroid, top_matches
from ..speakers.enrollment import (
    cleanup_prior_clips_for_segments,
    enroll_and_recentroid,
    recompute_centroid,
    resolve_or_create_profile,
    rollback_enrollment,
)
from ..speakers.segment_split import shift_segments_after
from ..speakers.turns import rebuild_turns_for_hearing
from ..schemas import (
    ActionResult,
    AdminTranscriptSegmentOut,
    AssignSegmentsPayload,
    AssignSegmentsResult,
    BulkCorrectPayload,
    BulkCorrectResult,
    CandidateOut,
    ClusterCandidateRollupOut,
    ClusterMemberOut,
    ClusterOut,
    ClustersResponse,
    CorrectPayload,
    CurrentResponse,
    HearingMomentsIn,
    HearingMomentsWriteResult,
    HearingReviewOut,
    HearingSpeakerSummary,
    HearingSummaryIn,
    LegislatorSaturation,
    MarkMixedPayload,
    MarkMixedResult,
    PendingHearingOut,
    PendingHearingsResponse,
    ReassignLabelPayload,
    RejectPayload,
    RejectResult,
    RematchResult,
    ReviewItemOut,
    ReviewQueueListItem,
    SaturationResponse,
    SearchResponse,
    SearchResultOut,
    SplitPayload,
    SplitSegmentPayload,
    SplitSegmentResult,
)

router = APIRouter(dependencies=[Depends(require_admin)])

log = logging.getLogger("media.admin")

# Cap how many of a reassigned label's segments get enrolled into the voiceprint
# (longest/cleanest first). Enough to meaningfully move the centroid without
# re-extracting embeddings for an entire many-hundred-segment speaker.
REASSIGN_ENROLL_SAMPLE_LIMIT = 6

DbSession = Annotated[AsyncSession, Depends(get_session)]
AdminEmail = Annotated[str, Depends(require_admin)]


@router.get("/whoami")
async def whoami(admin_email: AdminEmail) -> dict[str, str]:
    """Returns the authenticated admin's email. Used by the cluster-review
    token gate to validate a pasted X-Admin-Token before storing it."""
    return {"email": admin_email}


@router.post("/hearings/{hearing_id}/summary")
async def set_hearing_summary(
    hearing_id: uuid.UUID,
    payload: HearingSummaryIn,
    db: DbSession,
    admin_email: AdminEmail,
) -> dict:
    """Store a hearing's AI recap. The summary is GENERATED ELSEWHERE — an
    external app-side agent POSTs the finished recap here. This module never
    calls an LLM to produce it.

    Sets summary_text, summary_model (from payload.model), and
    summary_generated_at (server-side now). 404 if the hearing is unknown.
    """
    hearing = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="hearing not found")

    await db.execute(
        update(Hearing)
        .where(Hearing.id == hearing_id)
        .values(
            summary_text=payload.summary_text,
            summary_model=payload.model,
            summary_generated_at=func.now(),
        )
    )
    await db.commit()
    log.info(
        "hearing summary set: hearing_id=%s model=%s chars=%d by=%s",
        hearing_id,
        payload.model,
        len(payload.summary_text),
        admin_email,
    )
    return {"ok": True, "hearing_id": str(hearing_id)}


@router.post("/hearings/{hearing_id}/moments")
async def set_hearing_moments(
    hearing_id: uuid.UUID,
    payload: HearingMomentsIn,
    db: DbSession,
    admin_email: AdminEmail,
) -> HearingMomentsWriteResult:
    """Store a hearing's clip-feed moment set (specs/clip-feed.md). Moments are
    GENERATED ELSEWHERE — the app-side moment-ranking pass runs the trust gates
    (neutral titles, verbatim quotes rebuilt from real segments, the verified-
    speaker confidence bar) and POSTs the finished set here; this module never
    calls an LLM.

    REPLACE-ALL per hearing (a generator re-run supersedes the previous set;
    an empty list clears it), mirroring the witnesses re-capture. `idx` is
    assigned server-side from start_ms order. 404 if the hearing is unknown;
    422 when a moment's span is inverted.
    """
    hearing = (
        await db.execute(select(Hearing.id).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="hearing not found")

    for m in payload.moments:
        if m.start_ms >= m.end_ms:
            raise HTTPException(
                status_code=422,
                detail=f"moment span inverted: start_ms={m.start_ms} >= end_ms={m.end_ms}",
            )
        if m.seg_start_idx > m.seg_end_idx:
            raise HTTPException(
                status_code=422,
                detail=(
                    "moment segment span inverted: "
                    f"seg_start_idx={m.seg_start_idx} > seg_end_idx={m.seg_end_idx}"
                ),
            )
        if m.legislator_id is not None and m.external_speaker_id is not None:
            raise HTTPException(
                status_code=422,
                detail="a moment names at most one speaker identity",
            )

    await db.execute(
        delete(HearingMoment).where(HearingMoment.hearing_id == hearing_id)
    )
    ordered = sorted(payload.moments, key=lambda m: (m.start_ms, m.end_ms))
    for i, m in enumerate(ordered):
        db.add(
            HearingMoment(
                hearing_id=hearing_id,
                idx=i,
                start_ms=m.start_ms,
                end_ms=m.end_ms,
                seg_start_idx=m.seg_start_idx,
                seg_end_idx=m.seg_end_idx,
                title=m.title.strip(),
                kind=m.kind,
                bill=m.bill.strip() if m.bill else None,
                disposition=m.disposition,
                quote=m.quote,
                legislator_id=m.legislator_id,
                external_speaker_id=m.external_speaker_id,
                speaker_confidence=m.speaker_confidence,
                source_method=m.source_method,
                score=m.score,
                why=m.why,
                model=payload.model,
            )
        )
    await db.commit()
    log.info(
        "hearing moments set: hearing_id=%s model=%s count=%d by=%s",
        hearing_id,
        payload.model,
        len(ordered),
        admin_email,
    )
    return HearingMomentsWriteResult(
        ok=True, hearing_id=hearing_id, moments=len(ordered)
    )


def _ms_to_seconds(ms: int | None) -> float | None:
    return None if ms is None else ms / 1000.0


def _normalize_name(name: str) -> str:
    """Lowercased, single-spaced, trimmed — matches external_speakers
    `display_name_normalized` so dedup is reliable."""
    return " ".join(name.lower().split())


async def _load_profiles_by_id(
    db: AsyncSession, ids: list[uuid.UUID],
) -> dict[uuid.UUID, VoiceProfile]:
    """Bulk-load voice_profiles rows by id. Returns {} if ids is empty."""
    if not ids:
        return {}
    rows = (
        await db.execute(
            select(VoiceProfile).where(VoiceProfile.id.in_(ids))
        )
    ).scalars().all()
    return {row.id: row for row in rows}


async def _load_external_speakers_by_id(
    db: AsyncSession, ids: list[uuid.UUID],
) -> dict[uuid.UUID, ExternalSpeaker]:
    if not ids:
        return {}
    rows = (
        await db.execute(
            select(ExternalSpeaker).where(ExternalSpeaker.id.in_(ids))
        )
    ).scalars().all()
    return {row.id: row for row in rows}


async def _hydrate_candidates(
    raw: list[dict] | None, db: AsyncSession,
) -> list[CandidateOut]:
    """Resolve candidate ids (worker writes voice_profile_id; pre-0006 rows
    used `legislator_id`) into display-ready CandidateOut rows. Handles
    both legislator and external-speaker profiles via the polymorphic
    VoiceProfile row.
    """
    if not raw:
        return []

    # Collect both new-shape (voice_profile_id) and legacy-shape
    # (legislator_id) ids. For legacy, we resolve legislator_id → profile_id
    # via a single lookup.
    profile_ids: list[uuid.UUID] = []
    legacy_legislator_ids: list[uuid.UUID] = []
    evidence_external_ids: list[uuid.UUID] = []
    parsed_raw: list[tuple[dict, uuid.UUID | None, uuid.UUID | None]] = []
    for c in raw or []:
        # Evidence candidates (text-evidence layer) carry no voice_profile_id;
        # they hydrate directly from legislator_id / external_speaker_id. Collect
        # their external ids so we load those speaker rows too.
        if c.get("source") == "evidence":
            ev_eid = c.get("external_speaker_id")
            if ev_eid:
                try:
                    evidence_external_ids.append(uuid.UUID(str(ev_eid)))
                except ValueError:
                    pass
            parsed_raw.append((c, None, None))
            continue
        pid_str = c.get("voice_profile_id")
        legacy_lid_str = c.get("legislator_id")
        pid: uuid.UUID | None = None
        legacy_lid: uuid.UUID | None = None
        if pid_str:
            try:
                pid = uuid.UUID(str(pid_str))
                profile_ids.append(pid)
            except ValueError:
                pid = None
        elif legacy_lid_str:
            try:
                legacy_lid = uuid.UUID(str(legacy_lid_str))
                legacy_legislator_ids.append(legacy_lid)
            except ValueError:
                legacy_lid = None
        parsed_raw.append((c, pid, legacy_lid))

    # Fetch the profile rows (and resolve legacy legislator-id candidates
    # through their corresponding profile row).
    profiles_by_id = await _load_profiles_by_id(db, profile_ids)
    legacy_profiles: dict[uuid.UUID, VoiceProfile] = {}
    if legacy_legislator_ids:
        rows = (
            await db.execute(
                select(VoiceProfile).where(
                    VoiceProfile.legislator_id.in_(legacy_legislator_ids)
                )
            )
        ).scalars().all()
        legacy_profiles = {p.legislator_id: p for p in rows if p.legislator_id}

    # Hydrate legislator + external-speaker display info.
    legislators_by_id = await get_legislators_by_id()
    external_ids: list[uuid.UUID] = []
    for profile in list(profiles_by_id.values()) + list(legacy_profiles.values()):
        if profile.speaker_kind == "external" and profile.external_speaker_id:
            external_ids.append(profile.external_speaker_id)
    externals_by_id = await _load_external_speakers_by_id(
        db, external_ids + evidence_external_ids
    )

    out: list[CandidateOut] = []
    for c, pid, legacy_lid in parsed_raw:
        # Evidence candidate: build directly from the roster/external it names
        # (no voiceprint). voice_profile_id stays None; source='evidence'.
        if c.get("source") == "evidence":
            ev = _evidence_candidate_out(c, legislators_by_id, externals_by_id)
            if ev is not None:
                out.append(ev)
            continue
        profile: VoiceProfile | None = None
        if pid is not None:
            profile = profiles_by_id.get(pid)
        elif legacy_lid is not None:
            profile = legacy_profiles.get(legacy_lid)
        if profile is None:
            continue

        similarity = float(c.get("similarity", 0.0))
        if profile.speaker_kind == "legislator" and profile.legislator_id:
            leg = legislators_by_id.get(str(profile.legislator_id))
            if not leg:
                continue
            chamber = leg.get("chamber")
            party = leg.get("party")
            out.append(
                CandidateOut(
                    voice_profile_id=profile.id,
                    speaker_kind="legislator",
                    legislator_id=profile.legislator_id,
                    name=leg.get("full_name") or "Unknown",
                    similarity=similarity,
                    confidence=similarity,
                    chamber=chamber,
                    party=party,
                    role=role_label(chamber),
                    affiliation=affiliation_label(party, chamber),
                    photo_url=arkleg_photo_url(leg.get("arkleg_member_id"), chamber),
                )
            )
        elif profile.speaker_kind == "external" and profile.external_speaker_id:
            ext = externals_by_id.get(profile.external_speaker_id)
            if not ext:
                continue
            out.append(
                CandidateOut(
                    voice_profile_id=profile.id,
                    speaker_kind="external",
                    external_speaker_id=profile.external_speaker_id,
                    name=ext.display_name,
                    similarity=similarity,
                    confidence=similarity,
                    role="External Speaker",
                    affiliation=ext.notes,
                )
            )
    return out


def _evidence_candidate_out(
    c: dict, legislators_by_id: dict, externals_by_id: dict,
) -> CandidateOut | None:
    """Build a display-ready CandidateOut for a text-evidence candidate (a
    roster legislator or external named from the transcript, with no voiceprint
    yet). Returns None if the named identity can't be resolved for display."""
    similarity = float(c.get("similarity", 0.0))
    reasons = list(c.get("reasons") or [])
    lid = c.get("legislator_id")
    eid = c.get("external_speaker_id")
    if lid:
        leg = legislators_by_id.get(str(lid))
        if not leg:
            return None
        chamber = leg.get("chamber")
        party = leg.get("party")
        return CandidateOut(
            voice_profile_id=None, speaker_kind="legislator",
            legislator_id=uuid.UUID(str(lid)), name=leg.get("full_name") or "Unknown",
            similarity=similarity, confidence=similarity, chamber=chamber, party=party,
            role=role_label(chamber), affiliation=affiliation_label(party, chamber),
            photo_url=arkleg_photo_url(leg.get("arkleg_member_id"), chamber),
            reasons=reasons, source="evidence",
        )
    if eid:
        try:
            ext = externals_by_id.get(uuid.UUID(str(eid)))
        except ValueError:
            ext = None
        if not ext:
            return None
        return CandidateOut(
            voice_profile_id=None, speaker_kind="external",
            external_speaker_id=uuid.UUID(str(eid)), name=ext.display_name,
            similarity=similarity, confidence=similarity, role="External Speaker",
            affiliation=ext.notes, reasons=reasons, source="evidence",
        )
    return None


def _candidate_reject_keys(c: CandidateOut) -> set[str]:
    """Identity keys a reject can match. Voice candidates key on the raw
    voice_profile_id (backward-compatible with legacy rejected entries);
    evidence candidates key on leg:/ext: so distinct evidence names don't
    collide on the literal 'None'."""
    keys: set[str] = set()
    if c.voice_profile_id:
        keys.add(str(c.voice_profile_id))
    if c.legislator_id:
        keys.add(f"leg:{c.legislator_id}")
    if c.external_speaker_id:
        keys.add(f"ext:{c.external_speaker_id}")
    return keys


def _drop_rejected(
    candidates: list[CandidateOut], rejected_profile_ids: list | None
) -> list[CandidateOut]:
    """Filter out candidates the operator rejected for this label (the negative
    filter behind the 'No' button)."""
    if not rejected_profile_ids:
        return candidates
    rejected = {str(r) for r in rejected_profile_ids}
    return [c for c in candidates if not (_candidate_reject_keys(c) & rejected)]


async def _resolve_identity(
    db: AsyncSession,
    *,
    legislator_id: uuid.UUID | None,
    external_speaker_id: uuid.UUID | None,
    correct_name: str | None,
    acted_by: str,
    speaker_kind: str | None = None,
) -> tuple[uuid.UUID | None, uuid.UUID | None]:
    """Turn a CorrectPayload-shaped identity into a concrete
    (legislator_id, external_speaker_id) tuple. Exactly one will be set.

    Resolution order:
      1. Explicit legislator_id or external_speaker_id wins.
      2. If correct_name is provided, fuzzy-match a legislator first.
      3. If no legislator match, upsert an external_speakers row by
         normalized display name and return that.

    Raises HTTPException(400) when none of the three forms resolves to
    a usable identity.
    """
    if legislator_id is not None:
        return legislator_id, None
    if external_speaker_id is not None:
        return None, external_speaker_id

    if not correct_name or not correct_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide legislator_id, external_speaker_id, or correct_name",
        )

    matches = await search_legislators(correct_name, limit=1)
    if matches:
        try:
            return uuid.UUID(str(matches[0]["id"])), None
        except (KeyError, ValueError, TypeError):
            pass  # fall through to external

    # No legislator match — find or create an external_speakers row.
    normalized = _normalize_name(correct_name)
    existing = (
        await db.execute(
            select(ExternalSpeaker.id).where(
                ExternalSpeaker.display_name_normalized == normalized
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        # Newest operator assertion of the speaker's type wins.
        if speaker_kind is not None:
            await db.execute(
                update(ExternalSpeaker)
                .where(ExternalSpeaker.id == existing)
                .values(kind=speaker_kind)
            )
        return None, existing

    new_id = uuid.uuid4()
    await db.execute(
        ExternalSpeaker.__table__.insert().values(
            id=new_id,
            display_name=correct_name.strip(),
            display_name_normalized=normalized,
            kind=speaker_kind,
            created_by=acted_by,
        )
    )
    return None, new_id


async def _ensure_operator_witness(
    db: AsyncSession, *, hearing_id: uuid.UUID, name: str
) -> None:
    """ Record an operator-tagged witness on this hearing (source='operator').

    SLIQ witness agendas regularly miss ad-hoc speakers (agency staff called
    up without a clerk row); when an operator tags a created speaker as a
    witness, persist that so the witnesses rail + correction-dialog priors
    pick them up. Idempotent by (hearing, case-insensitive name); never
    touches SLIQ-sourced rows (and the SLIQ re-capture skips operator rows).
    """
    exists = (
        await db.execute(
            select(HearingWitness.id)
            .where(HearingWitness.hearing_id == hearing_id)
            .where(func.lower(HearingWitness.name) == name.strip().lower())
            .limit(1)
        )
    ).scalar_one_or_none()
    if exists is not None:
        return
    await db.execute(
        HearingWitness.__table__.insert().values(
            hearing_id=hearing_id,
            name=name.strip(),
            raw_text=name.strip(),
            source="operator",
        )
    )


async def _build_review_item_out(
    item: SpeakerReviewQueue, hearing: Hearing, db: AsyncSession,
) -> ReviewItemOut:
    candidates = _drop_rejected(
        await _hydrate_candidates(item.candidates, db), item.rejected_profile_ids
    )
    current_name = candidates[0].name if candidates else "Unknown"
    confidence = candidates[0].similarity if candidates else 0.0
    total_duration_seconds = _ms_to_seconds(item.total_duration_ms)
    hearing_date_str: str | None = None
    if hearing.date:
        hearing_date_str = hearing.date.isoformat() if isinstance(hearing.date, date_t) else str(hearing.date)
    return ReviewItemOut(
        id=item.id,
        hearing_id=item.hearing_id,
        speaker_label=item.diarization_label,
        current_name=current_name,
        confidence=confidence,
        transcript_excerpt=item.transcript_excerpt,
        candidates=candidates,
        clip_url=item.clip_url,
        clip_start_seconds=_ms_to_seconds(item.clip_start_ms),
        clip_end_seconds=_ms_to_seconds(item.clip_end_ms),
        video_url=hearing.video_url,
        hearing_name=hearing.title,
        hearing_date=hearing_date_str,
        committee_name=hearing.title,
        utterance_count=item.utterance_count,
        total_duration_seconds=total_duration_seconds,
        status=item.status,
        created_at=item.created_at,
    )


async def _next_pending_id(db: AsyncSession, exclude_id: int | None = None) -> int | None:
    stmt = (
        select(SpeakerReviewQueue.id)
        .where(SpeakerReviewQueue.status == "pending")
        .order_by(SpeakerReviewQueue.created_at.asc())
        .limit(1)
    )
    if exclude_id is not None:
        stmt = stmt.where(SpeakerReviewQueue.id != exclude_id)
    return (await db.execute(stmt)).scalar_one_or_none()


# ---------------------------------------------------------------------------
# Read endpoints
# ---------------------------------------------------------------------------


@router.get("/review-queue", response_model=list[ReviewQueueListItem])
async def list_review_queue(
    db: DbSession,
    status_filter: str = Query("pending", alias="status"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> list[ReviewQueueListItem]:
    stmt = (
        select(SpeakerReviewQueue, Hearing.title, Hearing.date)
        .join(Hearing, Hearing.id == SpeakerReviewQueue.hearing_id)
        .where(SpeakerReviewQueue.status == status_filter)
        .order_by(SpeakerReviewQueue.created_at.asc())
        .limit(limit)
        .offset(offset)
    )
    rows = (await db.execute(stmt)).all()
    return [
        ReviewQueueListItem(
            id=item.id,
            hearing_id=item.hearing_id,
            hearing_name=title,
            hearing_date=hdate,
            speaker_label=item.diarization_label,
            candidate_count=len(item.candidates or []),
            status=item.status,
            created_at=item.created_at,
        )
        for item, title, hdate in rows
    ]


@router.get("/review-queue/current", response_model=CurrentResponse)
async def get_current(db: DbSession) -> CurrentResponse:
    total_stmt = (
        select(func.count())
        .select_from(SpeakerReviewQueue)
        .where(SpeakerReviewQueue.status == "pending")
    )
    queue_total = (await db.execute(total_stmt)).scalar_one()
    if queue_total == 0:
        return CurrentResponse(item=None, queue_position=0, queue_total=0)
    item_id = await _next_pending_id(db)
    if item_id is None:
        return CurrentResponse(item=None, queue_position=0, queue_total=0)
    return CurrentResponse(
        item=await _load_full_item(db, item_id),
        queue_position=1,
        queue_total=queue_total,
    )


@router.get("/review-queue/{item_id}", response_model=ReviewItemOut)
async def get_review_item(item_id: int, db: DbSession) -> ReviewItemOut:
    return await _load_full_item(db, item_id)


async def _load_full_item(db: AsyncSession, item_id: int) -> ReviewItemOut:
    stmt = (
        select(SpeakerReviewQueue, Hearing)
        .join(Hearing, Hearing.id == SpeakerReviewQueue.hearing_id)
        .where(SpeakerReviewQueue.id == item_id)
    )
    row = (await db.execute(stmt)).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    item, hearing = row
    return await _build_review_item_out(item, hearing, db)


# ---------------------------------------------------------------------------
# Action endpoints
# ---------------------------------------------------------------------------


async def _record_confirmation(
    db: AsyncSession,
    *,
    item: SpeakerReviewQueue,
    action: str,
    legislator_id: uuid.UUID | None,
    acted_by: str,
    detail: dict | None = None,
) -> None:
    await db.execute(
        SpeakerConfirmation.__table__.insert().values(
            hearing_id=item.hearing_id,
            diarization_label=item.diarization_label,
            action=action,
            legislator_id=legislator_id,
            acted_by=acted_by,
            detail=detail,
        )
    )


async def _attribute_segments(
    db: AsyncSession,
    *,
    item: SpeakerReviewQueue,
    legislator_id: uuid.UUID | None,
    external_speaker_id: uuid.UUID | None = None,
) -> None:
    """Mark every transcript_segment for this (hearing, label) as
    operator-attributed. Exactly one of `legislator_id` / `external_speaker_id`
    is set (the other cleared) so the public read can show the speaker by name
    either way — external no longer has to be inferred via the voice profile."""
    await db.execute(
        update(TranscriptSegment)
        .where(
            TranscriptSegment.hearing_id == item.hearing_id,
            TranscriptSegment.diarization_label == item.diarization_label,
        )
        .values(
            legislator_id=legislator_id,
            external_speaker_id=external_speaker_id,
            source_method="manual",
        )
    )


async def _resolve_queue_item(
    db: AsyncSession,
    *,
    item: SpeakerReviewQueue,
    new_status: str,
    voice_profile_id: uuid.UUID | None,
    legislator_id: uuid.UUID | None,
    external_speaker_id: uuid.UUID | None,
    action: str,
    acted_by: str,
) -> None:
    """Mark the queue row resolved and record the resolved identity in
    `resolution` so /undo can roll back the right enrollment."""
    await db.execute(
        update(SpeakerReviewQueue)
        .where(SpeakerReviewQueue.id == item.id)
        .values(
            status=new_status,
            resolved_at=func.now(),
            resolved_by=acted_by,
            resolution={
                "action": action,
                "voice_profile_id": str(voice_profile_id) if voice_profile_id else None,
                "legislator_id": str(legislator_id) if legislator_id else None,
                "external_speaker_id": (
                    str(external_speaker_id) if external_speaker_id else None
                ),
            },
        )
    )


async def _load_item(db: AsyncSession, item_id: int) -> SpeakerReviewQueue:
    item = (
        await db.execute(
            select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id)
        )
    ).scalar_one_or_none()
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return item


async def _resolve_top_candidate_identity(
    db: AsyncSession, top: dict,
) -> tuple[uuid.UUID | None, uuid.UUID | None]:
    """The top candidate is a worker-generated dict carrying
    voice_profile_id (new shape) or legislator_id (legacy). Resolve it
    back to the kind-specific identity so the enrollment loop and
    audit log get the right values."""
    # Evidence candidate: it already carries the kind-specific identity.
    if top.get("source") == "evidence":
        lid = top.get("legislator_id")
        eid = top.get("external_speaker_id")
        try:
            return (
                uuid.UUID(str(lid)) if lid else None,
                uuid.UUID(str(eid)) if eid else None,
            )
        except (ValueError, TypeError):
            return None, None
    pid_str = top.get("voice_profile_id") or top.get("legislator_id")
    if not pid_str:
        return None, None
    try:
        pid = uuid.UUID(str(pid_str))
    except (ValueError, TypeError):
        return None, None

    # New-shape candidate carries voice_profile_id directly.
    if top.get("voice_profile_id"):
        profile = (
            await db.execute(select(VoiceProfile).where(VoiceProfile.id == pid))
        ).scalar_one_or_none()
        if profile is None:
            return None, None
        return profile.legislator_id, profile.external_speaker_id

    # Legacy-shape: pid is a legislator_id. Map straight through.
    return pid, None


@router.post("/review/{item_id}/approve", response_model=ActionResult)
async def approve(item_id: int, db: DbSession, admin_email: AdminEmail) -> ActionResult:
    item = await _load_item(db, item_id)
    candidates = item.candidates or []
    if not candidates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No candidates to approve — use /correct with an explicit identity",
        )
    top = candidates[0]
    legislator_id, external_speaker_id = await _resolve_top_candidate_identity(db, top)
    if legislator_id is None and external_speaker_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Top candidate doesn't resolve to a known profile",
        )

    await _attribute_segments(
        db, item=item, legislator_id=legislator_id, external_speaker_id=external_speaker_id
    )
    voice_profile_id, enrolled = await enroll_and_recentroid(
        db, item=item,
        legislator_id=legislator_id,
        external_speaker_id=external_speaker_id,
        acted_by=admin_email,
    )
    await _resolve_queue_item(
        db, item=item, new_status="resolved",
        voice_profile_id=voice_profile_id,
        legislator_id=legislator_id,
        external_speaker_id=external_speaker_id,
        action="approve", acted_by=admin_email,
    )
    await _record_confirmation(
        db, item=item, action="approve", legislator_id=legislator_id,
        acted_by=admin_email,
        detail={
            "similarity": top.get("similarity"),
            "enrolled_clips": enrolled,
            "voice_profile_id": str(voice_profile_id),
            "external_speaker_id": (
                str(external_speaker_id) if external_speaker_id else None
            ),
        },
    )
    next_id = await _next_pending_id(db, exclude_id=item.id)
    await db.commit()
    return ActionResult(ok=True, next_item_id=next_id)


@router.post("/review/{item_id}/correct", response_model=ActionResult)
async def correct(
    item_id: int, payload: CorrectPayload, db: DbSession, admin_email: AdminEmail
) -> ActionResult:
    item = await _load_item(db, item_id)

    legislator_id, external_speaker_id = await _resolve_identity(
        db,
        legislator_id=payload.legislator_id,
        external_speaker_id=payload.external_speaker_id,
        correct_name=payload.correct_name,
        acted_by=admin_email,
    )

    await _attribute_segments(
        db, item=item, legislator_id=legislator_id, external_speaker_id=external_speaker_id
    )
    voice_profile_id, enrolled = await enroll_and_recentroid(
        db, item=item,
        legislator_id=legislator_id,
        external_speaker_id=external_speaker_id,
        acted_by=admin_email,
    )
    await _resolve_queue_item(
        db, item=item, new_status="resolved",
        voice_profile_id=voice_profile_id,
        legislator_id=legislator_id,
        external_speaker_id=external_speaker_id,
        action="correct", acted_by=admin_email,
    )
    await _record_confirmation(
        db, item=item, action="correct", legislator_id=legislator_id,
        acted_by=admin_email,
        detail={
            "input": payload.model_dump(mode="json"),
            "enrolled_clips": enrolled,
            "voice_profile_id": str(voice_profile_id),
            "external_speaker_id": (
                str(external_speaker_id) if external_speaker_id else None
            ),
        },
    )
    next_id = await _next_pending_id(db, exclude_id=item.id)
    await db.commit()
    return ActionResult(ok=True, next_item_id=next_id)


@router.post("/review/{item_id}/skip", response_model=ActionResult)
async def skip(item_id: int, db: DbSession, admin_email: AdminEmail) -> ActionResult:
    item = await _load_item(db, item_id)
    await _resolve_queue_item(
        db, item=item, new_status="skipped",
        voice_profile_id=None, legislator_id=None, external_speaker_id=None,
        action="skip", acted_by=admin_email,
    )
    await _record_confirmation(
        db, item=item, action="skip", legislator_id=None, acted_by=admin_email,
    )
    next_id = await _next_pending_id(db, exclude_id=item.id)
    await db.commit()
    return ActionResult(ok=True, next_item_id=next_id)


@router.post("/items/{item_id}/rematch", response_model=RematchResult)
async def rematch_item(item_id: int, db: DbSession) -> RematchResult:
    """Re-score a PENDING review item's stored embeddings against the *current*
    voice_profiles and refresh its top-N candidate suggestions.

    Observe-only by design: this persists the refreshed candidates onto the
    queue row so a reload keeps them, but NEVER changes ``status``/``resolution``
    — the operator still confirms (human verdict stays terminal). The batch
    ``rematch.rematch_pending`` is the path that auto-attributes pending hits;
    this on-demand endpoint deliberately does not.
    """
    item = (
        await db.execute(
            select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id)
        )
    ).scalar_one_or_none()
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="item not found")
    if item.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="item already resolved — rematch only refreshes pending items",
        )

    def _top_sim(cands: list[CandidateOut]) -> float:
        return cands[0].similarity if cands else 0.0

    rejected = item.rejected_profile_ids or []

    # Legacy/malformed embeddings → no crash, candidates unchanged.
    embs = coerce_vectors(item.embeddings)
    if not embs:
        existing = _drop_rejected(await _hydrate_candidates(item.candidates, db), rejected)
        return RematchResult(
            ok=True, item_id=item_id, candidates=existing,
            top_similarity=_top_sim(existing), refreshed=False,
            detail="no usable embeddings on this label — candidates unchanged",
        )

    profiles, _kinds = await load_all_profiles(db)
    if not profiles:
        existing = _drop_rejected(await _hydrate_candidates(item.candidates, db), rejected)
        return RematchResult(
            ok=True, item_id=item_id, candidates=existing,
            top_similarity=_top_sim(existing), refreshed=False,
            detail="no voice profiles to match against",
        )

    # Same scoring the worker uses for initial suggestions: per-label centroid →
    # top-N nearest profiles (no threshold; the operator picks). Rejected
    # profiles are excluded — the negative filter from the 'No' button.
    rejected_set = {str(r) for r in rejected}
    scoreable = [(pid, c) for (pid, c) in profiles if str(pid) not in rejected_set]
    query = centroid(embs)
    raw = [
        {"voice_profile_id": str(m.legislator_id), "similarity": round(m.similarity, 4)}
        for m in top_matches(query, scoreable, n=3)
    ]
    # Preserve any text-evidence candidates across the voice re-score (rematch
    # only recomputes the voice suggestions; it must not nuke evidence).
    preserved_evidence = [
        c for c in (item.candidates or []) if c.get("source") == "evidence"
    ]
    merged = raw + preserved_evidence
    item.candidates = merged
    await db.commit()

    hydrated = _drop_rejected(await _hydrate_candidates(merged, db), rejected)
    return RematchResult(
        ok=True, item_id=item_id, candidates=hydrated,
        top_similarity=_top_sim(hydrated), refreshed=True,
    )


@router.post("/items/{item_id}/reject", response_model=RejectResult)
async def reject_candidate(
    item_id: int,
    payload: RejectPayload,
    db: DbSession,
    admin_email: AdminEmail,
) -> RejectResult:
    """The 'No' button. Records that this label is NOT the given voice profile
    (without claiming who it is) and returns the remaining candidates so the UI
    can re-ask about the next best guess.

    Negative filter: the rejected profile is persisted on the queue row, so it's
    dropped from this label's candidates everywhere and a re-match never
    auto-attributes it here. The item stays pending.
    """
    item = (
        await db.execute(
            select(SpeakerReviewQueue).where(SpeakerReviewQueue.id == item_id)
        )
    ).scalar_one_or_none()
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="item not found")
    if item.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="item already resolved — reject only applies to pending items",
        )

    # Identity key: raw voice_profile_id (legacy-compatible) for a voice
    # candidate, or leg:/ext: for an evidence candidate (no voiceprint).
    if payload.voice_profile_id:
        pid = str(payload.voice_profile_id)
    elif payload.legislator_id:
        pid = f"leg:{payload.legislator_id}"
    elif payload.external_speaker_id:
        pid = f"ext:{payload.external_speaker_id}"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="reject requires voice_profile_id, legislator_id, or external_speaker_id",
        )
    rejected = list(item.rejected_profile_ids or [])
    if pid not in rejected:
        rejected.append(pid)
        # Reassign (not in-place mutate) so SQLAlchemy flags the JSONB dirty.
        item.rejected_profile_ids = rejected
        await _record_confirmation(
            db, item=item, action="reject", legislator_id=None,
            acted_by=admin_email, detail={"rejected_candidate_key": pid},
        )
        await db.commit()

    remaining = _drop_rejected(await _hydrate_candidates(item.candidates, db), rejected)
    return RejectResult(
        ok=True, item_id=item_id, candidates=remaining, rejected_count=len(rejected)
    )


@router.post("/review/{item_id}/undo", response_model=ActionResult)
async def undo(item_id: int, db: DbSession, admin_email: AdminEmail) -> ActionResult:
    item = await _load_item(db, item_id)
    if item.status == "pending":
        return ActionResult(ok=True, next_item_id=item.id)

    res = item.resolution or {}
    prior_voice_profile_id: uuid.UUID | None = None
    if isinstance(res, dict):
        raw_pid = res.get("voice_profile_id")
        if raw_pid:
            try:
                prior_voice_profile_id = uuid.UUID(str(raw_pid))
            except (ValueError, TypeError):
                prior_voice_profile_id = None
        # Legacy resolution rows (pre-0006) only have legislator_id. Map it
        # back to the corresponding voice_profile_id.
        if prior_voice_profile_id is None:
            raw_lid = res.get("legislator_id")
            if raw_lid:
                try:
                    legacy_lid = uuid.UUID(str(raw_lid))
                except (ValueError, TypeError):
                    legacy_lid = None
                if legacy_lid is not None:
                    prior_voice_profile_id = (
                        await db.execute(
                            select(VoiceProfile.id).where(
                                VoiceProfile.legislator_id == legacy_lid
                            )
                        )
                    ).scalar_one_or_none()

    # Revert transcript_segments: clear the manual attribution. The worker's
    # earlier voice_match decision (if any) is gone — segments fall back to
    # the unknown state until a re-match pass.
    await db.execute(
        update(TranscriptSegment)
        .where(
            TranscriptSegment.hearing_id == item.hearing_id,
            TranscriptSegment.diarization_label == item.diarization_label,
            TranscriptSegment.source_method == "manual",
        )
        .values(
            legislator_id=None,
            external_speaker_id=None,
            source_method="unknown",
            confidence=None,
        )
    )

    removed = 0
    if prior_voice_profile_id is not None:
        removed = await rollback_enrollment(
            db, item=item, voice_profile_id=prior_voice_profile_id,
        )

    await db.execute(
        update(SpeakerReviewQueue)
        .where(SpeakerReviewQueue.id == item.id)
        .values(status="pending", resolved_at=None, resolved_by=None, resolution=None)
    )
    await _record_confirmation(
        db, item=item, action="undo", legislator_id=None, acted_by=admin_email,
        detail={
            "prior_voice_profile_id": (
                str(prior_voice_profile_id) if prior_voice_profile_id else None
            ),
            "removed_clips": removed,
        },
    )
    await db.commit()
    return ActionResult(ok=True, next_item_id=item.id)


@router.post("/review/{item_id}/split", response_model=ActionResult)
async def split_(item_id: int, payload: SplitPayload, db: DbSession, admin_email: AdminEmail) -> ActionResult:
    # Legacy split (keep_indices / split_indices) — superseded by
    # /assign-segments which takes one set of indices + one identity.
    # Composing two assign-segments calls covers the same workflow.
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Use /review/{item_id}/assign-segments — call it once per identity",
    )


@router.post(
    "/review/{item_id}/assign-segments",
    response_model=AssignSegmentsResult,
)
async def assign_segments(
    item_id: int,
    payload: AssignSegmentsPayload,
    db: DbSession,
    admin_email: AdminEmail,
) -> AssignSegmentsResult:
    """Per-segment split: peel off N selected segment indices under one
    diarization label and assign them to a different identity.

    Re-extracts ECAPA embeddings for just those segments, attributes
    each transcript_segments row, enrolls those clips against the
    target voice profile, and recentroids. The remaining segments under
    the same diarization_label stay pending on the queue row — the
    operator can resolve them in a separate pass (approve / correct /
    another split).

    Resolution semantics: if every transcript_segments row under the
    (hearing, diarization_label) of this queue item is now attributed
    (source_method == 'manual'), the queue row auto-resolves.
    """
    item = await _load_item(db, item_id)

    legislator_id, external_speaker_id = await _resolve_identity(
        db,
        legislator_id=payload.legislator_id,
        external_speaker_id=payload.external_speaker_id,
        correct_name=payload.correct_name,
        acted_by=admin_email,
        speaker_kind=payload.speaker_kind,
    )
    if payload.speaker_kind == "witness" and external_speaker_id is not None and payload.correct_name:
        await _ensure_operator_witness(
            db, hearing_id=item.hearing_id, name=payload.correct_name
        )

    # Fetch the specific transcript_segments the operator picked, scoped
    # to this hearing + diarization label so a stray idx from a different
    # speaker can't sneak in.
    seg_rows = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == item.hearing_id)
                .where(TranscriptSegment.diarization_label == item.diarization_label)
                .where(TranscriptSegment.idx.in_(payload.segment_indices))
            )
        ).scalars().all()
    )
    if not seg_rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No transcript segments match the given indices under this speaker",
        )

    voice_profile_id = await resolve_or_create_profile(
        db,
        legislator_id=legislator_id,
        external_speaker_id=external_speaker_id,
    )

    # Enrollment subset: every picked segment is ATTRIBUTED to the identity,
    # but only `enroll_rows` teach the centroid. For the one-clip Confirm loop
    # the frontend passes the whole cluster as segment_indices and just the
    # vetted clean turn as enroll_only_indices, so messy/outlier audio in the
    # cluster never poisons the voiceprint. None = enroll all (split-mode).
    if payload.enroll_only_indices is not None:
        enroll_set = set(payload.enroll_only_indices)
        enroll_rows = [r for r in seg_rows if r.idx in enroll_set]
    else:
        enroll_rows = seg_rows

    # Override cleanup: any segment we're ENROLLING that was previously enrolled
    # against another profile gets its old clips removed first; the old profile
    # is recentroided (or deleted if no clips remain). Without this the override
    # would leave the wrong profile poisoned.
    cleaned = await cleanup_prior_clips_for_segments(
        db,
        hearing_id=item.hearing_id,
        segments=[(r.start_ms, r.end_ms) for r in enroll_rows],
    )

    # Re-extract embeddings for these segments. extract_speaker_embeddings_from_url
    # drops segments shorter than MIN_SEGMENT_DURATION and caps at
    # MAX_SEGMENTS_PER_SPEAKER; that's fine here because all we need are
    # the embeddings (the per-segment attribution happens regardless of
    # whether any given segment got an embedding back).
    embeddings: list[list[float]] = []
    if item.clip_url and enroll_rows:
        seg_dicts = [
            {
                "speaker": item.diarization_label,
                "start_ms": int(r.start_ms),
                "end_ms": int(r.end_ms),
            }
            for r in enroll_rows
        ]
        try:
            # min_embeddings=1: the operator vets a single clean turn and we
            # enroll exactly that one clip. The =2 worker floor (too-noisy to
            # seed cold) doesn't apply — this is a human-confirmed sample.
            by_label = await asyncio.to_thread(
                functools.partial(
                    extract_speaker_embeddings_from_url,
                    item.clip_url,
                    seg_dicts,
                    min_embeddings=1,
                )
            )
            embeddings = by_label.get(item.diarization_label, [])
        except Exception:  # noqa: BLE001
            embeddings = []

    # Attribute the picked segments to the chosen identity. legislator_id
    # is set when kind=legislator and cleared (None) when kind=external —
    # downstream public consumers join through voice_profile_id for the
    # external display name.
    await db.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.hearing_id == item.hearing_id)
        .where(TranscriptSegment.diarization_label == item.diarization_label)
        .where(TranscriptSegment.idx.in_(payload.segment_indices))
        .values(
            legislator_id=legislator_id,
            external_speaker_id=external_speaker_id,
            source_method="manual",
        )
    )

    # Enroll one clip per recovered embedding. ECAPA returns them ordered
    # by source-segment duration descending, so pair them with the longest
    # selected segments — that's how the worker's enqueue path arranges
    # the same data.
    enrolled_clips = 0
    if embeddings:
        sorted_rows = sorted(
            enroll_rows, key=lambda r: r.end_ms - r.start_ms, reverse=True
        )[: len(embeddings)]
        clip_rows = [
            {
                "voice_profile_id": voice_profile_id,
                "hearing_id": item.hearing_id,
                "segment_idx": row.idx,
                "start_ms": row.start_ms,
                "end_ms": row.end_ms,
                "embedding": emb,
                "confirmed_by": admin_email,
            }
            for row, emb in zip(sorted_rows, embeddings)
        ]
        await db.execute(VoiceEnrollmentClip.__table__.insert(), clip_rows)
        enrolled_clips = len(clip_rows)

        # Recentroid from all clips for this profile (shared helper — clips in,
        # centroid out). We just inserted clips, so the profile is never empty.
        await recompute_centroid(db, voice_profile_id, delete_if_empty=False)

    # Auto-resolve the queue row when every segment under (hearing, label)
    # is now attributed. Anything still source_method != 'manual' keeps
    # the row pending.
    unresolved_count = (
        await db.execute(
            select(func.count())
            .select_from(TranscriptSegment)
            .where(TranscriptSegment.hearing_id == item.hearing_id)
            .where(TranscriptSegment.diarization_label == item.diarization_label)
            .where(TranscriptSegment.source_method == "unknown")
        )
    ).scalar_one()
    queue_resolved = unresolved_count == 0
    if queue_resolved:
        await _resolve_queue_item(
            db, item=item, new_status="resolved",
            voice_profile_id=voice_profile_id,
            legislator_id=legislator_id,
            external_speaker_id=external_speaker_id,
            action="split", acted_by=admin_email,
        )

    await _record_confirmation(
        db, item=item, action="split", legislator_id=legislator_id,
        acted_by=admin_email,
        detail={
            "segment_indices": payload.segment_indices,
            "voice_profile_id": str(voice_profile_id),
            "external_speaker_id": (
                str(external_speaker_id) if external_speaker_id else None
            ),
            "enrolled_clips": enrolled_clips,
            "queue_resolved": queue_resolved,
            "override_clips_cleaned": cleaned,
        },
    )
    await db.commit()

    return AssignSegmentsResult(
        ok=True,
        voice_profile_id=voice_profile_id,
        segments_assigned=len(seg_rows),
        enrolled_clips=enrolled_clips,
        queue_resolved=queue_resolved,
    )


async def _ensure_queue_item(
    db: AsyncSession, hearing: Hearing, diarization_label: str,
) -> SpeakerReviewQueue | None:
    """Find the review-queue row for (hearing, label), or create a minimal one if
    none exists. A confidently voice-matched label is auto-attributed by the worker
    and never queued, so reassigning it needs a row to hang the assign-segments
    override on. Mirrors the orphan-backfill in get_hearing_review. Returns None
    when the label has no transcript segments at all.
    """
    existing = (
        await db.execute(
            select(SpeakerReviewQueue)
            .where(SpeakerReviewQueue.hearing_id == hearing.id)
            .where(SpeakerReviewQueue.diarization_label == diarization_label)
            .order_by(SpeakerReviewQueue.id.asc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    segs = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing.id)
                .where(TranscriptSegment.diarization_label == diarization_label)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars().all()
    )
    if not segs:
        return None

    excerpt = " ".join(s.text for s in segs[:3])[:1000] or None
    total_duration_ms = sum(s.end_ms - s.start_ms for s in segs)
    new_id = (
        await db.execute(
            SpeakerReviewQueue.__table__.insert()
            .values(
                hearing_id=hearing.id,
                diarization_label=diarization_label,
                transcript_excerpt=excerpt,
                candidates=[],
                clip_url=hearing.audio_url,
                clip_start_ms=segs[0].start_ms,
                clip_end_ms=segs[-1].end_ms,
                utterance_count=len(segs),
                total_duration_ms=total_duration_ms,
                embeddings=None,  # confirm-time re-extraction handles it
                status="pending",
            )
            .returning(SpeakerReviewQueue.id)
        )
    ).scalar_one()
    await db.commit()
    return await _load_item(db, new_id)


async def _enroll_reassigned_label(
    *,
    item_id: int,
    legislator_id: uuid.UUID | None,
    external_speaker_id: uuid.UUID | None,
    correct_name: str | None,
    enroll_segment_indices: list[int],
    acted_by: str,
) -> None:
    """Background voiceprint enrollment after a reassign.

    Teaches the corrected speaker's profile from a bounded sample of the
    reassigned segments — re-extracts embeddings from the hearing audio (slow,
    hence off the request path), enrolls the clips, recomputes the centroid. Once
    the profile improves, the media worker's periodic re-match sweep propagates
    the correction across the pending backlog on its own.

    Best-effort: any failure leaves the already-committed transcript correction
    intact, just without a centroid bump. Uses its own session (the request's is
    closed by the time a BackgroundTask runs).
    """
    if not enroll_segment_indices:
        return
    try:
        async with session_scope() as db:
            await assign_segments(
                item_id,
                AssignSegmentsPayload(
                    segment_indices=enroll_segment_indices,
                    legislator_id=legislator_id,
                    external_speaker_id=external_speaker_id,
                    correct_name=correct_name,
                    enroll_only_indices=None,  # enroll the whole bounded sample
                ),
                db,
                acted_by,
            )
    except Exception:
        log.exception("reassign: background enrollment failed for item %s (non-fatal)", item_id)


@router.post("/hearings/{hearing_id}/reassign-label", response_model=AssignSegmentsResult)
async def reassign_label(
    hearing_id: uuid.UUID,
    payload: ReassignLabelPayload,
    db: DbSession,
    admin_email: AdminEmail,
    background_tasks: BackgroundTasks,
) -> AssignSegmentsResult:
    """Reassign an already-attributed diarization label to a new identity, scoped
    by (hearing, label) instead of a queue item id.

    The Phase-2 override path: a confidently voice-matched speaker has no pending
    review row, so the queue-item endpoints can't reach it. This ensures a queue
    row exists, then re-attributes the segments INSTANTLY (no enrollment on the
    request path — that audio download/extract is what hung the save). When
    `payload.enroll` (default), it then enrolls a bounded sample of the corrected
    voice into the profile in the BACKGROUND, so the voiceprint improves and the
    worker's periodic re-match sweep trickles the fix across the backlog.
    `segment_indices` defaults to every segment under the label.
    """
    hearing = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="hearing not found")

    # Every segment under this (hearing, label) with its duration — the default
    # reassign set, and the basis for picking the longest clips to enroll.
    seg_rows = (
        await db.execute(
            select(
                TranscriptSegment.idx,
                TranscriptSegment.start_ms,
                TranscriptSegment.end_ms,
            )
            .where(TranscriptSegment.hearing_id == hearing_id)
            .where(TranscriptSegment.diarization_label == payload.diarization_label)
            .order_by(TranscriptSegment.idx.asc())
        )
    ).all()
    if not seg_rows:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"no transcript segments for diarization label {payload.diarization_label!r}",
        )
    all_indices = [r.idx for r in seg_rows]

    item = await _ensure_queue_item(db, hearing, payload.diarization_label)
    if item is None:  # defensive — seg_rows is non-empty, so segments exist
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="could not resolve a review row for that label",
        )

    indices = payload.segment_indices if payload.segment_indices else all_indices
    # SYNC: re-attribute only — fast. enroll_only_indices=[] skips the embedding
    # extraction that would otherwise download the full hearing audio.
    result = await assign_segments(
        item.id,
        AssignSegmentsPayload(
            segment_indices=indices,
            legislator_id=payload.legislator_id,
            external_speaker_id=payload.external_speaker_id,
            correct_name=payload.correct_name,
            enroll_only_indices=[],
            speaker_kind=payload.speaker_kind,
        ),
        db,
        admin_email,
    )

    # BACKGROUND: enroll the longest few corrected segments so the voiceprint
    # learns; the worker's re-match sweep then trickles it across the backlog.
    if payload.enroll:
        dur = {r.idx: (r.end_ms - r.start_ms) for r in seg_rows}
        enroll_idx = sorted(
            (i for i in indices if i in dur), key=lambda i: dur[i], reverse=True
        )[:REASSIGN_ENROLL_SAMPLE_LIMIT]
        if enroll_idx:
            background_tasks.add_task(
                _enroll_reassigned_label,
                item_id=item.id,
                legislator_id=payload.legislator_id,
                external_speaker_id=payload.external_speaker_id,
                correct_name=payload.correct_name,
                enroll_segment_indices=enroll_idx,
                acted_by=admin_email,
            )

    return result


@router.post(
    "/hearings/{hearing_id}/segments/{segment_idx}/split",
    response_model=SplitSegmentResult,
)
async def split_segment(
    hearing_id: uuid.UUID,
    segment_idx: int,
    payload: SplitSegmentPayload,
    db: DbSession,
    admin_email: AdminEmail,
) -> SplitSegmentResult:
    """Sub-segment split (#29): cut ONE transcript segment in two at a word
    boundary and reassign one half to a different identity. For bleed-over —
    a diarized utterance that actually contains two voices, usually at the
    segment's start or end, which whole-segment reassignment can't express.

    Mechanics:
      * The text is split at `split_offset`; the audio boundary is
        INTERPOLATED proportionally from the character offset (there is no
        word-level timing). The original row keeps its idx and becomes the
        first half; a new row is inserted at idx+1 with the second half, and
        every later idx in the hearing shifts up by one (entity_review_queue
        and voice_enrollment_clips idx references shift with them).
      * The reassigned half gets source_method='manual'; the other half keeps
        the segment's current attribution. Both halves keep the original
        diarization_label so they stay reachable by label-scoped corrections.
      * Enrollment hygiene: the interpolated boundary is approximate, so
        NEITHER half is enrolled into any voice profile, and clips previously
        enrolled from the original (bled) segment are deleted, with the
        affected profile recentroided.
      * Turns are rebuilt; text_corrections provenance no longer maps to the
        halves and is cleared on both.
    """
    hearing = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="hearing not found")

    seg = (
        await db.execute(
            select(TranscriptSegment)
            .where(TranscriptSegment.hearing_id == hearing_id)
            .where(TranscriptSegment.idx == segment_idx)
        )
    ).scalar_one_or_none()
    if seg is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="segment not found")

    if payload.expected_text is not None and payload.expected_text != seg.text:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Segment text changed since it was loaded — reload and retry",
        )

    text = seg.text
    if payload.split_offset >= len(text):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="split_offset is past the end of the segment text",
        )
    first_text = text[: payload.split_offset].rstrip()
    second_text = text[payload.split_offset :].lstrip()
    if not first_text or not second_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both halves of the split must contain text",
        )

    # Capture the pre-split row before any UPDATE touches it — the ORM object
    # goes stale once Core updates run underneath it.
    orig_start_ms, orig_end_ms = seg.start_ms, seg.end_ms
    orig_label = seg.diarization_label
    inherited = {
        "legislator_id": seg.legislator_id,
        "external_speaker_id": seg.external_speaker_id,
        "source_method": seg.source_method,
        "confidence": seg.confidence,
        "evidence": seg.evidence,
    }

    # No word-level timing exists; interpolate the boundary from the character
    # offset. Good enough for playback/seek — and explicitly NOT good enough
    # for enrollment, which is why split halves never teach a voiceprint.
    span = orig_end_ms - orig_start_ms
    split_ms = orig_start_ms + round(span * payload.split_offset / len(text))
    split_ms = min(max(split_ms, orig_start_ms), orig_end_ms)

    legislator_id, external_speaker_id = await _resolve_identity(
        db,
        legislator_id=payload.legislator_id,
        external_speaker_id=payload.external_speaker_id,
        correct_name=payload.correct_name,
        acted_by=admin_email,
        speaker_kind=payload.speaker_kind,
    )
    if payload.speaker_kind == "witness" and external_speaker_id is not None and payload.correct_name:
        await _ensure_operator_witness(
            db, hearing_id=hearing_id, name=payload.correct_name
        )

    # The original segment's audio is bled by definition — any clip enrolled
    # from it is poisoning a centroid right now. Remove and recentroid.
    cleaned = await cleanup_prior_clips_for_segments(
        db,
        hearing_id=hearing_id,
        segments=[(orig_start_ms, orig_end_ms)],
    )

    # Shift every later segment (and its idx references) up one idx to make
    # room at segment_idx + 1.
    await shift_segments_after(db, hearing_id, segment_idx, 1)

    new_identity = {
        "legislator_id": legislator_id,
        "external_speaker_id": external_speaker_id,
        "source_method": "manual",
        "confidence": None,
        "evidence": {
            "sub_segment_split": {
                "source_idx": segment_idx,
                "boundary": "interpolated",
            }
        },
    }

    # Original row keeps its idx and becomes the first half.
    await db.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.id == seg.id)
        .values(
            end_ms=split_ms,
            text=first_text,
            text_corrections=None,
            **(new_identity if payload.reassign == "first" else {}),
        )
    )
    # Second half is a new row at idx + 1 (the slot the shift just opened).
    await db.execute(
        TranscriptSegment.__table__.insert().values(
            hearing_id=hearing_id,
            idx=segment_idx + 1,
            start_ms=split_ms,
            end_ms=orig_end_ms,
            text=second_text,
            diarization_label=orig_label,
            turn_id=None,
            text_corrections=None,
            **(new_identity if payload.reassign == "second" else inherited),
        )
    )

    # The identity map still holds the pre-split row; expire it so the turn
    # rebuild reads the post-split values.
    db.expire(seg)
    await rebuild_turns_for_hearing(db, hearing_id)

    await db.execute(
        SpeakerConfirmation.__table__.insert().values(
            hearing_id=hearing_id,
            diarization_label=orig_label or "",
            action="split",
            legislator_id=legislator_id,
            acted_by=admin_email,
            detail={
                "kind": "sub_segment",
                "segment_idx": segment_idx,
                "new_idx": segment_idx + 1,
                "split_offset": payload.split_offset,
                "split_ms": split_ms,
                "reassign": payload.reassign,
                "external_speaker_id": (
                    str(external_speaker_id) if external_speaker_id else None
                ),
                "clips_cleaned": cleaned,
            },
        )
    )
    await db.commit()

    return SplitSegmentResult(
        ok=True,
        first_idx=segment_idx,
        second_idx=segment_idx + 1,
        split_ms=split_ms,
        clips_cleaned=cleaned,
    )


@router.post(
    "/review/{item_id}/mark-segments-mixed",
    response_model=MarkMixedResult,
)
async def mark_segments_mixed(
    item_id: int,
    payload: MarkMixedPayload,
    db: DbSession,
    admin_email: AdminEmail,
) -> MarkMixedResult:
    """Tag N segments under one diarization label as 'mixed' — multiple
    voices in one utterance, un-enrollable. NO identity is assigned, NO
    voice_profiles row is touched, NO enrollment clips are created. The
    segments are simply removed from future voice-fingerprinting work.

    Centroid integrity matters more than UX convenience here: if these
    segments were assigned to ANY identity (legislator or external) and
    we enrolled the audio, the resulting clips would poison that
    centroid with another speaker's voice. 'mixed' is the safe valve.

    Auto-resolves the queue row if every segment under (hearing, label)
    is now non-pending (manual / voice_match / evidence / mixed).
    """
    item = await _load_item(db, item_id)

    seg_rows = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == item.hearing_id)
                .where(TranscriptSegment.diarization_label == item.diarization_label)
                .where(TranscriptSegment.idx.in_(payload.segment_indices))
            )
        ).scalars().all()
    )
    if not seg_rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No transcript segments match the given indices under this speaker",
        )

    # Override cleanup: clear any prior enrollment for these segments so
    # the wrong profile doesn't keep growing from misattributed audio.
    cleaned = await cleanup_prior_clips_for_segments(
        db,
        hearing_id=item.hearing_id,
        segments=[(r.start_ms, r.end_ms) for r in seg_rows],
    )

    await db.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.hearing_id == item.hearing_id)
        .where(TranscriptSegment.diarization_label == item.diarization_label)
        .where(TranscriptSegment.idx.in_(payload.segment_indices))
        .values(
            legislator_id=None,
            external_speaker_id=None,
            source_method="mixed",
            confidence=None,
        )
    )

    unresolved_count = (
        await db.execute(
            select(func.count())
            .select_from(TranscriptSegment)
            .where(TranscriptSegment.hearing_id == item.hearing_id)
            .where(TranscriptSegment.diarization_label == item.diarization_label)
            .where(TranscriptSegment.source_method == "unknown")
        )
    ).scalar_one()
    queue_resolved = unresolved_count == 0
    if queue_resolved:
        await _resolve_queue_item(
            db, item=item, new_status="resolved",
            voice_profile_id=None,
            legislator_id=None,
            external_speaker_id=None,
            action="mark_mixed", acted_by=admin_email,
        )

    await _record_confirmation(
        db, item=item, action="mark_mixed", legislator_id=None,
        acted_by=admin_email,
        detail={
            "segment_indices": payload.segment_indices,
            "queue_resolved": queue_resolved,
            "override_clips_cleaned": cleaned,
        },
    )
    await db.commit()

    return MarkMixedResult(
        ok=True,
        segments_marked=len(seg_rows),
        queue_resolved=queue_resolved,
    )


# ---------------------------------------------------------------------------
# Cluster review — group pending items by voice similarity across hearings
# ---------------------------------------------------------------------------


@router.get("/clusters", response_model=ClustersResponse)
async def list_clusters(
    db: DbSession,
    threshold: float = Query(
        DEFAULT_CLUSTER_THRESHOLD, ge=0.5, le=1.0,
        description="Cosine similarity floor for merging two queue rows into "
                    "the same cluster. Default 0.85 — tight enough to keep "
                    "the same human together, loose enough to handle "
                    "mic/room drift across hearings.",
    ),
) -> ClustersResponse:
    total_pending_stmt = (
        select(func.count())
        .select_from(SpeakerReviewQueue)
        .where(SpeakerReviewQueue.status == "pending")
    )
    total_pending = (await db.execute(total_pending_stmt)).scalar_one()

    rows_stmt = (
        select(SpeakerReviewQueue, Hearing.title, Hearing.date)
        .join(Hearing, Hearing.id == SpeakerReviewQueue.hearing_id)
        .where(SpeakerReviewQueue.status == "pending")
        .where(SpeakerReviewQueue.embeddings.is_not(None))
        .order_by(SpeakerReviewQueue.id.asc())
    )
    rows = (await db.execute(rows_stmt)).all()

    members: list[ClusterMember] = []
    item_by_id: dict[int, tuple[SpeakerReviewQueue, str | None, date_t | None]] = {}
    for item, htitle, hdate in rows:
        embs = item.embeddings or []
        if not embs:
            continue
        members.append(
            ClusterMember(
                item_id=item.id,
                centroid=per_item_centroid([list(e) for e in embs]),
                candidates=item.candidates or [],
            )
        )
        item_by_id[item.id] = (item, htitle, hdate)

    clusters = cluster_members(members, threshold=threshold)

    # Bulk-resolve the candidate ids across all clusters in one go so we
    # don't N+1 the DB. Pre-0006 candidates carry `legislator_id` (the
    # actual legislator UUID, not a voice_profile_id); the rollup keys
    # off whatever UUID was present. We try voice_profile_id first; if
    # that misses, we fall back to a legislator_id lookup.
    candidate_ids = list({
        r.voice_profile_id
        for c in clusters
        for r in c.candidate_rollup
    })
    profiles_by_id = await _load_profiles_by_id(db, candidate_ids)
    # Fallback for legacy candidates: any id that didn't resolve as a
    # voice_profile_id may actually be a legislator_id from old worker runs.
    legacy_unresolved = [pid for pid in candidate_ids if pid not in profiles_by_id]
    if legacy_unresolved:
        legacy_rows = (
            await db.execute(
                select(VoiceProfile).where(
                    VoiceProfile.legislator_id.in_(legacy_unresolved)
                )
            )
        ).scalars().all()
        # Map BOTH directions so the same id key works downstream.
        for p in legacy_rows:
            if p.legislator_id:
                profiles_by_id[p.legislator_id] = p
    legislators_by_id = await get_legislators_by_id()
    external_ids = [
        p.external_speaker_id
        for p in profiles_by_id.values()
        if p.speaker_kind == "external" and p.external_speaker_id
    ]
    externals_by_id = await _load_external_speakers_by_id(db, external_ids)

    cluster_outs: list[ClusterOut] = []
    singletons: list[ClusterMemberOut] = []
    for c in clusters:
        member_outs = [_cluster_member_out(item_by_id[m.item_id]) for m in c.members]
        if len(c.members) == 1:
            singletons.append(member_outs[0])
            continue
        rollup_outs: list[ClusterCandidateRollupOut] = []
        for r in c.candidate_rollup:
            profile = profiles_by_id.get(r.voice_profile_id)
            if profile is None:
                continue
            if profile.speaker_kind == "legislator" and profile.legislator_id:
                leg = legislators_by_id.get(str(profile.legislator_id)) or {}
                rollup_outs.append(
                    ClusterCandidateRollupOut(
                        voice_profile_id=profile.id,
                        speaker_kind="legislator",
                        legislator_id=profile.legislator_id,
                        name=leg.get("full_name"),
                        role=role_label(leg.get("chamber")),
                        affiliation=affiliation_label(leg.get("party"), leg.get("chamber")),
                        support_count=r.support_count,
                        max_similarity=r.max_similarity,
                        mean_similarity=r.mean_similarity,
                    )
                )
            elif profile.speaker_kind == "external" and profile.external_speaker_id:
                ext = externals_by_id.get(profile.external_speaker_id)
                if ext is None:
                    continue
                rollup_outs.append(
                    ClusterCandidateRollupOut(
                        voice_profile_id=profile.id,
                        speaker_kind="external",
                        external_speaker_id=profile.external_speaker_id,
                        name=ext.display_name,
                        role="External Speaker",
                        affiliation=ext.notes,
                        support_count=r.support_count,
                        max_similarity=r.max_similarity,
                        mean_similarity=r.mean_similarity,
                    )
                )
        cluster_outs.append(
            ClusterOut(
                cluster_id=_cluster_id_from_members(c.members),
                size=len(c.members),
                total_utterances=sum(mo.utterance_count or 0 for mo in member_outs),
                total_duration_seconds=sum(
                    mo.total_duration_seconds or 0.0 for mo in member_outs
                ),
                members=member_outs,
                candidate_rollup=rollup_outs,
            )
        )

    return ClustersResponse(
        threshold=threshold,
        total_pending=total_pending,
        total_with_embeddings=len(members),
        clusters=cluster_outs,
        singletons=singletons,
    )


def _cluster_id_from_members(members: list[ClusterMember]) -> str:
    """Stable id from sorted item ids — same cluster → same id across calls."""
    ids = sorted(m.item_id for m in members)
    # Short hex digest, readable for debugging. abs() to dodge sign on hash().
    h = abs(hash(tuple(ids))) & 0xFFFFFFFF
    return f"c_{h:08x}"


def _cluster_member_out(
    row: tuple[SpeakerReviewQueue, str | None, date_t | None],
) -> ClusterMemberOut:
    item, htitle, hdate = row
    return ClusterMemberOut(
        item_id=item.id,
        hearing_id=item.hearing_id,
        hearing_name=htitle,
        hearing_date=hdate,
        diarization_label=item.diarization_label,
        transcript_excerpt=item.transcript_excerpt,
        clip_url=item.clip_url,
        clip_start_seconds=_ms_to_seconds(item.clip_start_ms),
        clip_end_seconds=_ms_to_seconds(item.clip_end_ms),
        utterance_count=item.utterance_count,
        total_duration_seconds=_ms_to_seconds(item.total_duration_ms),
    )


@router.post("/review/bulk-correct", response_model=BulkCorrectResult)
async def bulk_correct(
    payload: BulkCorrectPayload, db: DbSession, admin_email: AdminEmail,
) -> BulkCorrectResult:
    """Resolve N pending items to the same identity in one call.

    Used by the cluster review UI: operator confirms a cluster of similar
    voices is speaker X (legislator or external), the call resolves every
    item in the cluster, enrolls all clips, and recentroids the underlying
    profile once per resolution. The identity-resolution shape mirrors
    /correct — legislator_id, external_speaker_id, or correct_name.

    Items already not-pending are silently skipped (idempotent for the
    case where someone resolved a member through the single-item UI).
    """
    legislator_id, external_speaker_id = await _resolve_identity(
        db,
        legislator_id=payload.legislator_id,
        external_speaker_id=payload.external_speaker_id,
        correct_name=payload.correct_name,
        acted_by=admin_email,
    )

    items_stmt = (
        select(SpeakerReviewQueue)
        .where(SpeakerReviewQueue.id.in_(payload.item_ids))
        .where(SpeakerReviewQueue.status == "pending")
    )
    items = list((await db.execute(items_stmt)).scalars().all())
    items_by_id = {item.id: item for item in items}

    resolved = 0
    enrolled_total = 0
    voice_profile_id: uuid.UUID | None = None
    skipped: list[int] = []
    for item_id in payload.item_ids:
        item = items_by_id.get(item_id)
        if item is None:
            skipped.append(item_id)
            continue
        await _attribute_segments(
        db, item=item, legislator_id=legislator_id, external_speaker_id=external_speaker_id
    )
        voice_profile_id, n = await enroll_and_recentroid(
            db, item=item,
            legislator_id=legislator_id,
            external_speaker_id=external_speaker_id,
            acted_by=admin_email,
        )
        enrolled_total += n
        await _resolve_queue_item(
            db, item=item, new_status="resolved",
            voice_profile_id=voice_profile_id,
            legislator_id=legislator_id,
            external_speaker_id=external_speaker_id,
            action="correct", acted_by=admin_email,
        )
        await _record_confirmation(
            db, item=item, action="correct", legislator_id=legislator_id,
            acted_by=admin_email,
            detail={
                "source": "cluster_bulk",
                "cluster_size": len(payload.item_ids),
                "voice_profile_id": str(voice_profile_id),
                "external_speaker_id": (
                    str(external_speaker_id) if external_speaker_id else None
                ),
            },
        )
        resolved += 1
    await db.commit()
    return BulkCorrectResult(
        ok=True,
        resolved_count=resolved,
        enrolled_clips=enrolled_total,
        skipped_item_ids=skipped,
    )


# ---------------------------------------------------------------------------
# Hearing-walk — work through one hearing's pending speakers top-to-bottom
# ---------------------------------------------------------------------------


@router.get("/hearings/pending", response_model=PendingHearingsResponse)
async def list_pending_hearings(
    db: DbSession,
    limit: int = Query(40, ge=1, le=200),
    jurisdiction: str | None = Query(
        None,
        description=(
            "Two-letter state scope, e.g. 'AR' or 'MS' (case-insensitive). Omit "
            "to span every jurisdiction (unchanged legacy behavior)."
        ),
    ),
) -> PendingHearingsResponse:
    """Hearings with at least one pending review-queue item, ordered by
    hearing date desc. Each row carries the count of pending diarization
    labels so the operator can pick high-leverage hearings first.
    """
    pending_counts = (
        await db.execute(
            select(
                SpeakerReviewQueue.hearing_id,
                func.count(SpeakerReviewQueue.id).label("cnt"),
            )
            .where(SpeakerReviewQueue.status == "pending")
            .group_by(SpeakerReviewQueue.hearing_id)
        )
    ).all()
    if not pending_counts:
        return PendingHearingsResponse(hearings=[])

    by_hearing = {row.hearing_id: row.cnt for row in pending_counts}
    hearing_stmt = (
        select(Hearing)
        .where(Hearing.id.in_(list(by_hearing.keys())))
        .order_by(Hearing.date.desc().nullslast(), Hearing.id.asc())
        .limit(limit)
    )
    if jurisdiction:
        hearing_stmt = hearing_stmt.where(
            Hearing.jurisdiction == jurisdiction.upper()
        )
    hearing_rows = (await db.execute(hearing_stmt)).scalars().all()

    out: list[PendingHearingOut] = []
    for h in hearing_rows:
        out.append(
            PendingHearingOut(
                hearing_id=h.id,
                title=h.title,
                date=h.date if isinstance(h.date, date_t) else None,
                committee_name=None,  # platform lookup deferred — keep light
                duration_ms=h.duration_ms,
                pending_count=by_hearing.get(h.id, 0),
                total_labels=by_hearing.get(h.id, 0),
                jurisdiction=h.jurisdiction,
            )
        )
    return PendingHearingsResponse(hearings=out)


@router.get("/hearings/{hearing_id}/review", response_model=HearingReviewOut)
async def get_hearing_review(hearing_id: uuid.UUID, db: DbSession) -> HearingReviewOut:
    """Full hearing-level review state. Returns transcript + every
    diarization label with pending queue items (with hydrated candidates),
    plus already-resolved labels for spot-checking.

    Backfills orphan queue rows on read: when a diarization label has
    unresolved transcript_segments but no SpeakerReviewQueue row (because
    the worker dropped it for being too short for ECAPA — fewer than
    MIN_EMBEDDINGS_PER_SPEAKER), this endpoint creates a queue row with
    empty embeddings/candidates so the operator can still review it. The
    assign-segments and mark-segments-mixed endpoints both re-extract or
    skip enrollment as needed, so the missing embeddings don't block any
    flow.
    """
    hearing = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    segments = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing_id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars().all()
    )

    # Detect orphan labels: diarization labels with at least one
    # unresolved transcript segment, but no existing review-queue row.
    existing_label_set = {
        row.diarization_label
        for row in (
            await db.execute(
                select(SpeakerReviewQueue.diarization_label).where(
                    SpeakerReviewQueue.hearing_id == hearing_id
                )
            )
        ).all()
    }
    orphan_label_segments: dict[str, list[TranscriptSegment]] = {}
    for s in segments:
        if not s.diarization_label or s.source_method != "unknown":
            continue
        if s.diarization_label in existing_label_set:
            continue
        orphan_label_segments.setdefault(s.diarization_label, []).append(s)

    if orphan_label_segments:
        new_rows = []
        for label, segs in orphan_label_segments.items():
            segs_sorted = sorted(segs, key=lambda r: r.idx)
            excerpt = " ".join(r.text for r in segs_sorted[:3])[:1000] or None
            total_duration_ms = sum(r.end_ms - r.start_ms for r in segs_sorted)
            new_rows.append({
                "hearing_id": hearing_id,
                "diarization_label": label,
                "transcript_excerpt": excerpt,
                "candidates": [],
                "clip_url": hearing.audio_url,
                "clip_start_ms": segs_sorted[0].start_ms,
                "clip_end_ms": segs_sorted[-1].end_ms,
                "utterance_count": len(segs_sorted),
                "total_duration_ms": total_duration_ms,
                "embeddings": None,  # confirm-time re-extraction handles it
                "status": "pending",
            })
        await db.execute(SpeakerReviewQueue.__table__.insert(), new_rows)
        await db.commit()

    queue_rows = list(
        (
            await db.execute(
                select(SpeakerReviewQueue)
                .where(SpeakerReviewQueue.hearing_id == hearing_id)
                .order_by(
                    SpeakerReviewQueue.status.asc(),
                    SpeakerReviewQueue.diarization_label.asc(),
                )
            )
        ).scalars().all()
    )

    # Hydrate transcript with legislator names + external speaker names
    # for already-attributed segments.
    legislator_ids = {
        s.legislator_id for s in segments if s.legislator_id is not None
    }
    legislators_by_id = await get_legislators_by_id() if legislator_ids else {}
    legislator_names: dict[uuid.UUID, str] = {}
    for lid in legislator_ids:
        leg = legislators_by_id.get(str(lid))
        if leg and leg.get("full_name"):
            legislator_names[lid] = leg["full_name"]

    external_ids = {
        s.external_speaker_id for s in segments if s.external_speaker_id is not None
    }
    externals_by_id = await _load_external_speakers_by_id(db, list(external_ids))

    def _seg_display(leg_id, ext_id) -> str | None:
        if leg_id is not None and legislator_names.get(leg_id):
            return legislator_names[leg_id]
        if ext_id is not None and ext_id in externals_by_id:
            return externals_by_id[ext_id].display_name
        return None

    transcript_out = [
        AdminTranscriptSegmentOut(
            idx=s.idx,
            start_ms=s.start_ms,
            end_ms=s.end_ms,
            text=s.text,
            diarization_label=s.diarization_label,
            legislator_id=s.legislator_id,
            legislator_name=legislator_names.get(s.legislator_id) if s.legislator_id else None,
            external_speaker_id=s.external_speaker_id,
            speaker_display_name=_seg_display(s.legislator_id, s.external_speaker_id),
            confidence=s.confidence,
            source_method=s.source_method or "unknown",
        )
        for s in segments
    ]

    # Build per-speaker summaries from queue rows.
    pending: list[HearingSpeakerSummary] = []
    resolved: list[HearingSpeakerSummary] = []
    for item in queue_rows:
        candidates = _drop_rejected(
            await _hydrate_candidates(item.candidates, db), item.rejected_profile_ids
        )
        top_conf = candidates[0].similarity if candidates else 0.0
        summary = HearingSpeakerSummary(
            item_id=item.id,
            diarization_label=item.diarization_label,
            utterance_count=item.utterance_count or 0,
            total_duration_seconds=(item.total_duration_ms or 0) / 1000.0,
            first_appearance_seconds=(item.clip_start_ms or 0) / 1000.0,
            transcript_excerpt=item.transcript_excerpt,
            candidates=candidates,
            top_candidate_confidence=top_conf,
        )
        if item.status == "pending":
            pending.append(summary)
        else:
            resolved.append(summary)

    # Dedup-aware clamp values so the reviewer's player never wanders into the
    # replayed tail of a doubled recording (same logic as the public transcript).
    _span = stored_dedup(hearing.post_processing_flags).get("duplicated_span_ms")
    return HearingReviewOut(
        hearing_id=hearing.id,
        title=hearing.title,
        date=hearing.date if isinstance(hearing.date, date_t) else None,
        committee_name=None,
        jurisdiction=hearing.jurisdiction,
        video_url=hearing.video_url,
        audio_url=hearing.audio_url,
        duration_ms=hearing.duration_ms,
        content_duration_ms=content_duration_ms_for(
            hearing.duration_ms, hearing.post_processing_flags
        ),
        duplicated_span_ms=(
            list(_span)
            if isinstance(_span, (list, tuple)) and len(_span) == 2
            else None
        ),
        segments=transcript_out,
        speakers=pending,
        resolved_speakers=resolved,
    )


# ---------------------------------------------------------------------------
# Search + saturation
# ---------------------------------------------------------------------------


@router.get("/search", response_model=SearchResponse)
async def search(
    db: DbSession,
    q: str = Query(..., min_length=2),
    jurisdiction: str | None = Query(
        None,
        description=(
            "Two-letter state scope, e.g. 'AR' or 'MS' (case-insensitive). The "
            "review screen passes the hearing's jurisdiction so candidates are "
            "scoped to that state's legislators. Omit to span every state."
        ),
    ),
) -> SearchResponse:
    """Fuzzy lookup across legislators and external speakers in one shot.

    Legislator results come from platform-api's search_legislators
    (fuzzy on full_name + last_name), scoped to ``jurisdiction`` when given.
    External-speaker results come from a simple LIKE on display_name.
    Returned in a single list, each row discriminated by `kind` so the
    frontend can route the resolution payload back with the right id.
    """
    legislator_matches = await search_legislators(q, limit=15, jurisdiction=jurisdiction)
    leg_results = [
        SearchResultOut(
            kind="legislator",
            legislator_id=uuid.UUID(str(m["id"])),
            name=m.get("full_name") or "",
            role=role_label(m.get("chamber")),
            affiliation=affiliation_label(m.get("party"), m.get("chamber")),
            photo_url=arkleg_photo_url(m.get("arkleg_member_id"), m.get("chamber")),
            source="platform",
        )
        for m in legislator_matches
        if "id" in m
    ]

    like_pat = f"%{q.lower()}%"
    ext_rows = (
        await db.execute(
            select(ExternalSpeaker)
            .where(ExternalSpeaker.display_name_normalized.like(like_pat))
            .order_by(ExternalSpeaker.display_name.asc())
            .limit(15)
        )
    ).scalars().all()
    ext_results = [
        SearchResultOut(
            kind="external",
            external_speaker_id=row.id,
            name=row.display_name,
            role="External Speaker",
            affiliation=row.notes,
            source="media",
        )
        for row in ext_rows
    ]

    return SearchResponse(results=leg_results + ext_results)


@router.get("/saturation", response_model=SaturationResponse)
async def saturation(db: DbSession) -> SaturationResponse:
    total_profiles = (
        await db.execute(select(func.count()).select_from(VoiceProfile))
    ).scalar_one()
    total_pending = (
        await db.execute(
            select(func.count())
            .select_from(SpeakerReviewQueue)
            .where(SpeakerReviewQueue.status == "pending")
        )
    ).scalar_one()
    profile_rows = (
        await db.execute(
            select(
                VoiceProfile.id,
                VoiceProfile.speaker_kind,
                VoiceProfile.legislator_id,
                VoiceProfile.external_speaker_id,
                VoiceProfile.sample_count,
                VoiceProfile.last_updated,
            ).order_by(VoiceProfile.sample_count.desc())
        )
    ).all()
    legislators_by_id = await get_legislators_by_id()
    external_ids = [
        row.external_speaker_id for row in profile_rows if row.external_speaker_id
    ]
    externals_by_id = await _load_external_speakers_by_id(db, external_ids)
    legislators: list[LegislatorSaturation] = []
    for vp_id, kind, legislator_id, ext_id, sample_count, last_updated in profile_rows:
        name: str | None = None
        if kind == "legislator" and legislator_id:
            name = (legislators_by_id.get(str(legislator_id)) or {}).get("full_name")
        elif kind == "external" and ext_id:
            ext = externals_by_id.get(ext_id)
            name = ext.display_name if ext else None
        legislators.append(
            LegislatorSaturation(
                voice_profile_id=vp_id,
                speaker_kind=kind,
                legislator_id=legislator_id,
                external_speaker_id=ext_id,
                name=name,
                sample_count=sample_count,
                last_updated=last_updated,
            )
        )
    return SaturationResponse(
        total_profiles=total_profiles,
        total_pending_review=total_pending,
        legislators=legislators,
    )
