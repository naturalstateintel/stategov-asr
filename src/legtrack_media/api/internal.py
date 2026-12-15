"""Internal endpoints called by the VPS video-downloader and the
v1→v2 Firestore port script.

Service-token gated. Idempotent on natural keys so retries are safe.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from datetime import date as date_t
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from .. import stages
from ..account_purge import purge_account
from ..auth import allowed_issuers, require_internal_token
from ..db import get_session
from ..hearing_dedupe import dedupe_key
from ..live_feed import pending_flag
from ..live_provisional import MARKER as PROVISIONAL_MARKER
from ..live_provisional import STATUS as PROVISIONAL
from ..live_provisional import lock_recording
from ..models import Hearing, TranscriptSegment, VoiceProfile
from ..platform import resolve_scheduled_meeting_by_slug
from ..platform_link import resolve_platform_link

log = logging.getLogger("legtrack_media.internal")

router = APIRouter(dependencies=[Depends(require_internal_token)])

DbSession = Annotated[AsyncSession, Depends(get_session)]


class HearingReadyPayload(BaseModel):
    arkleg_hearing_id: str = Field(..., description="ArkLeg-side hearing identifier")
    platform_scheduled_meeting_id: uuid.UUID | None = None
    # `(date, alias-resolved committee)` slug — preferred join key
    # going forward. When present, media looks it up via platform-api
    # to fill `platform_scheduled_meeting_id` if the caller didn't
    # already. See docs/media-platform-join-design.md.
    arkleg_hearing_slug: str | None = None
    committee_id_ext: str | None = None
    title: str | None = None
    date: date_t | None = None
    video_url: str
    audio_url: str | None = None
    duration_ms: int | None = None
    sliq_content_id: str | None = None
    # Two-letter state scope. Defaults 'AR' so the AR VPS worker (which omits it)
    # is unchanged; the MS YouTube worker sends 'MS'. The Docket sends 'LOCAL'.
    jurisdiction: str = "AR"
    # 'assemblyai' (default): the worker transcribes audio_url. 'external': the
    # caller imports its own transcript through /internal/transcripts/import, so
    # the row starts 'pending' and the worker never submits it to AssemblyAI.
    transcript_source: Literal["assemblyai", "external"] = "assemblyai"
    # VPS video-first fast path: MP4 landed on Bunny while MP3 is still extracting.
    audio_pending: bool = False

    @model_validator(mode="after")
    def _audio_for_assemblyai(self) -> HearingReadyPayload:
        if self.transcript_source == "assemblyai" and not self.audio_url and not self.audio_pending:
            raise ValueError("audio_url is required unless transcript_source is 'external' or audio_pending is true")
        return self


async def _find_duplicate_canonical(
    db: AsyncSession, payload: HearingReadyPayload
) -> uuid.UUID | None:
    """Ingest-time duplicate guard (0021): does this NEW arkleg_hearing_id
    actually describe a hearing we already hold under a different slug?

    The VPS emits inconsistent slugs (punctuation + truncation) for one
    committee, so the arkleg_hearing_id upsert alone inserts a second row.
    Identity is asserted only on same jurisdiction + date +
    norm_for_match(title) AND equal duration_ms (both present), provided the
    two rows do not carry conflicting SLIQ content ids. Fail-safe like the
    platform matcher: no duration,
    no match, or an ambiguous (>1) match all return None and the insert
    proceeds exactly as before — two visible rows beat one wrong merge.

    Checked first: a shared non-null ``sliq_content_id``. SLIQ's content id
    names one recording, and unlike duration the VPS always sends it for AR
    hearings (audit 2026-10-18: two dup pairs shared one, the duration guard
    never fired). Same jurisdiction is required and a conflicting date vetoes
    the match. If legacy duplicates already share the id, the oldest visible
    row is the canonical (deterministic; those rows are left untouched).
    """
    if payload.sliq_content_id:
        sliq_hits = (
            (
                await db.execute(
                    select(Hearing)
                    .where(
                        Hearing.sliq_content_id == payload.sliq_content_id,
                        Hearing.jurisdiction == (payload.jurisdiction or "AR").upper(),
                        Hearing.superseded_by_hearing_id.is_(None),
                    )
                    .order_by(Hearing.created_at.asc(), Hearing.id.asc())
                )
            )
            .scalars()
            .all()
        )
        for h in sliq_hits:
            if payload.date is None or h.date is None or h.date == payload.date:
                return h.id

    key = dedupe_key(payload.jurisdiction, payload.date, payload.title)
    if key is None or payload.duration_ms is None:
        return None
    candidates = (
        (
            await db.execute(
                select(Hearing).where(
                    Hearing.date == payload.date,
                    Hearing.jurisdiction == key[0],
                    Hearing.superseded_by_hearing_id.is_(None),
                )
            )
        )
        .scalars()
        .all()
    )
    hits = [
        h
        for h in candidates
        if h.duration_ms == payload.duration_ms
        and dedupe_key(h.jurisdiction, h.date, h.title) == key
        and not (
            payload.sliq_content_id is not None
            and h.sliq_content_id is not None
            and h.sliq_content_id != payload.sliq_content_id
        )
    ]
    if len(hits) == 1:
        return hits[0].id
    return None


class HearingStateResponse(BaseModel):
    id: uuid.UUID
    arkleg_hearing_id: str
    sliq_content_id: str | None = None
    ingest_status: str
    ingest_error: str | None = None
    video_url: str | None
    audio_url: str | None
    created: bool = Field(
        ..., description="True if this call created the row; False if it already existed"
    )


async def _provisional_row(db: AsyncSession, payload: HearingReadyPayload) -> Hearing | None:
    """The provisional row (live_provisional.py) holding this payload's SLIQ recording, if any.

    Same content id, same jurisdiction, not superseded, and no conflicting date. The caller
    holds the recording's advisory lock, so the row cannot appear or move meanwhile.
    """
    rows = (
        await db.execute(
            select(Hearing)
            .where(
                Hearing.sliq_content_id == payload.sliq_content_id,
                Hearing.jurisdiction == (payload.jurisdiction or "AR").upper(),
                Hearing.ingest_status == PROVISIONAL,
                Hearing.superseded_by_hearing_id.is_(None),
            )
            .order_by(Hearing.created_at.asc(), Hearing.id.asc())
            .with_for_update()
        )
    ).scalars().all()
    return next((h for h in rows if payload.date is None or h.date is None or h.date == payload.date), None)


async def _adopt_provisional(
    db: AsyncSession, row: Hearing, payload: HearingReadyPayload, payload_meeting_id: uuid.UUID | None
) -> HearingStateResponse:
    """Turn a provisional row into the archive hearing: same id, no second row.

    The VPS identity wins where it has one (arkleg id, title, date, link, slug) and the
    provisional row fills the gaps. The row becomes `downloaded` with the live flag pending and
    a fresh ingest_status_at, so live_handoff builds the record inside its wait window and its
    merged transcript replaces the provisional segments. The provisional marker stays until
    that write (or AssemblyAI's, if the handoff rejects the live text), so readers keep the
    transcript and keep it labelled provisional meanwhile.
    """
    flags = dict(row.post_processing_flags or {})
    seen = flags.get(PROVISIONAL_MARKER) or {}
    flags["live"] = await pending_flag(payload.sliq_content_id) or {
        "status": "pending", "since": datetime.now(UTC).isoformat(),
        "final_segments": seen.get("final_segments"), "connections": seen.get("connections"),
    }
    meeting_id = payload_meeting_id or row.platform_scheduled_meeting_id
    slug = payload.arkleg_hearing_slug or row.arkleg_hearing_slug
    if meeting_id is None and payload.title and payload.date and (payload.jurisdiction or "AR").upper() == "AR":
        meeting_id, resolved_slug = await resolve_platform_link(payload.title, payload.date)
        slug = slug or resolved_slug
    values: dict = {
        "arkleg_hearing_id": payload.arkleg_hearing_id,
        "platform_scheduled_meeting_id": meeting_id,
        "arkleg_hearing_slug": slug,
        "committee_id_ext": payload.committee_id_ext or row.committee_id_ext,
        "title": payload.title or row.title,
        "date": payload.date or row.date,
        "video_url": payload.video_url,
        "audio_url": payload.audio_url,
        "ingest_status": "downloaded",
        "ingest_status_at": func.now(),
        "ingest_error": None,
        "post_processing_flags": flags,
    }
    if payload.duration_ms is not None:
        values["duration_ms"] = payload.duration_ms
    await db.execute(update(Hearing).where(Hearing.id == row.id).values(**values))
    await db.commit()
    log.info("hearing_ready: %s adopted provisional hearing %s (SLIQ %s)",
             payload.arkleg_hearing_id, row.id, payload.sliq_content_id)
    return HearingStateResponse(
        id=row.id,
        arkleg_hearing_id=payload.arkleg_hearing_id,
        sliq_content_id=row.sliq_content_id,
        ingest_status="downloaded",
        ingest_error=None,
        video_url=payload.video_url,
        audio_url=payload.audio_url,
        created=False,
    )


async def _mark_ready(db: AsyncSession, hearing_id: uuid.UUID, payload: HearingReadyPayload) -> None:
    """The `ready` stage (stages.py): the recording's Bunny URLs landed. Never
    fails the ready call; the first arrival is kept on a VPS retry."""
    try:
        await stages.record(
            db, hearing_id, "ready", detail={"audio": payload.audio_url is not None}
        )
        await db.commit()
    except Exception:
        await db.rollback()
        log.exception("ready stage write failed for %s", hearing_id)


class StageIn(BaseModel):
    stage: str = Field(..., max_length=32)
    # When the stage happened, if not now (the VPS reports a live end it saw earlier).
    at: datetime | None = None
    detail: dict | None = None


class StageOut(BaseModel):
    hearing_id: uuid.UUID
    stage: str
    recorded: bool


async def _hearing_by_key(db: AsyncSession, key: str) -> Hearing | None:
    """A hearing by media UUID or by ArkLeg hearing id (what the VPS knows)."""
    try:
        cond = Hearing.id == uuid.UUID(key)
    except ValueError:
        cond = Hearing.arkleg_hearing_id == key
    return (await db.execute(select(Hearing).where(cond))).scalar_one_or_none()


@router.post("/hearings/{hearing_key}/stage", response_model=StageOut)
async def record_stage(
    body: StageIn,
    db: DbSession,
    hearing_key: str = Path(..., max_length=128),
) -> StageOut:
    """Record one post-meeting stage for a hearing (stages.py), from the VPS
    downloader (`live_ended`, `vod_final`, `downloaded`) or the-clip-api
    (`clip_snapshot`). Idempotent: the first arrival is kept."""
    if body.stage not in stages.STAGE_ORDER:
        raise HTTPException(status_code=422, detail=f"unknown stage {body.stage!r}")
    hearing = await _hearing_by_key(db, hearing_key)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    at = body.at
    if at is not None:
        if at.tzinfo is None:
            at = at.replace(tzinfo=UTC)
        # A clock far ahead would poison the latency stats; clamp to now.
        at = min(at, datetime.now(UTC))
    wrote = await stages.record(db, hearing.id, body.stage, at=at, detail=body.detail)
    await db.commit()
    return StageOut(hearing_id=hearing.id, stage=body.stage, recorded=wrote)


@router.get("/stats/stages")
async def stage_latency(db: DbSession, days: int = 7) -> dict:
    """p50/p90 seconds per post-meeting stage over the last `days` days."""
    return await stages.latency_stats(db, max(1, min(days, 90)))


@router.post("/hearings/ready", response_model=HearingStateResponse)
async def hearing_ready(
    payload: HearingReadyPayload, db: DbSession
) -> HearingStateResponse:
    """VPS calls this once a video+audio pair is uploaded to Bunny.

    Idempotent on `arkleg_hearing_id`. First call inserts a row with
    `ingest_status='downloaded'`. Subsequent calls return the existing row's
    state (the VPS uses this to know it can move on).

    If `arkleg_hearing_slug` is provided and `platform_scheduled_meeting_id`
    is not, we resolve the slug against platform-api before insert. AR
    payloads routinely arrive with NO slug at all, so when that leaves the
    link unresolved we fall back to resolving from title+date server-side
    (same fail-safe matcher as the backfill — unique match or NULL). Failures
    are non-fatal — slug and title are persisted either way so the unlinked
    state stays visible (media-platform-join design), and the worker's relink
    sweep retries later.
    """
    resolved_meeting_id = payload.platform_scheduled_meeting_id
    if resolved_meeting_id is None and payload.arkleg_hearing_slug:
        resolved_meeting_id = await resolve_scheduled_meeting_by_slug(
            payload.arkleg_hearing_slug
        )

    # One writer per SLIQ recording at a time: the provisional publisher takes the same lock.
    if payload.sliq_content_id:
        await lock_recording(db, payload.sliq_content_id)

    # Existence pre-check so `created` stays honest (do_update returns the id on
    # both insert and update). The current link comes along so a re-ingest of an
    # already-linked hearing skips re-resolution.
    existing = (
        await db.execute(
            select(Hearing.id, Hearing.platform_scheduled_meeting_id).where(
                Hearing.arkleg_hearing_id == payload.arkleg_hearing_id
            )
        )
    ).first()
    existing_id = existing[0] if existing is not None else None
    already_linked = existing is not None and existing[1] is not None

    # The live feed heard this hearing end and a provisional row already holds it
    # (live_provisional.py): the archive takes that row over instead of adding one.
    if existing_id is None and payload.sliq_content_id and payload.transcript_source != "external":
        provisional = await _provisional_row(db, payload)
        if provisional is not None:
            adopted = await _adopt_provisional(db, provisional, payload, resolved_meeting_id)
            await _mark_ready(db, adopted.id, payload)
            return adopted

    # A NEW arkleg_hearing_id may still be a duplicate of a hearing we already
    # hold under a differently-punctuated/truncated slug. The row is inserted
    # anyway (so the VPS's by-arkleg-id existence check keeps answering 200 and
    # it never re-downloads), but born superseded — hidden from every read and
    # skipped by the worker.
    supersede_to: uuid.UUID | None = None
    if existing_id is None:
        supersede_to = await _find_duplicate_canonical(db, payload)

    resolved_slug: str | None = None
    if (
        resolved_meeting_id is None
        and not already_linked
        and payload.title
        and payload.date
        and (payload.jurisdiction or "AR").upper() == "AR"
    ):
        resolved_meeting_id, resolved_slug = await resolve_platform_link(
            payload.title, payload.date
        )
    slug_value = payload.arkleg_hearing_slug or resolved_slug

    # A new hearing the live service heard waits for its live record instead of batch
    # (live_feed.py). Set on insert, so the worker never sees it unflagged.
    insert_flags: dict = {}
    if existing_id is None and supersede_to is None and payload.transcript_source != "external":
        live = await pending_flag(payload.sliq_content_id)
        if live is not None:
            insert_flags["post_processing_flags"] = {"live": live}

    # On a re-ingest (a forced backfill re-download of a truncated/looped capture)
    # refresh the bytes-pointer so the new full archive's URLs land — the old
    # on_conflict_do_nothing silently no-op'd, stranding the bad recording. Only
    # fields the caller actually sends are updated: NEVER null out duration_ms (the
    # VPS omits it; the worker derives it from AssemblyAI). ingest_status is left
    # untouched on conflict — the reset-for-redownload endpoint owns the reset.
    conflict_set = {"video_url": payload.video_url}
    if payload.audio_url is not None:
        conflict_set["audio_url"] = payload.audio_url
    if payload.sliq_content_id is not None:
        conflict_set["sliq_content_id"] = payload.sliq_content_id
    if payload.duration_ms is not None:
        conflict_set["duration_ms"] = payload.duration_ms
    # Re-ingest of a still-unlinked hearing re-resolves the platform link.
    # COALESCE(existing, new) fills NULLs only — an established link or slug
    # is never overwritten by a later, possibly different resolution.
    if resolved_meeting_id is not None:
        conflict_set["platform_scheduled_meeting_id"] = func.coalesce(
            Hearing.platform_scheduled_meeting_id, resolved_meeting_id
        )
    if slug_value is not None:
        conflict_set["arkleg_hearing_slug"] = func.coalesce(
            Hearing.arkleg_hearing_slug, slug_value
        )

    stmt = (
        pg_insert(Hearing)
        .values(
            arkleg_hearing_id=payload.arkleg_hearing_id,
            platform_scheduled_meeting_id=resolved_meeting_id,
            arkleg_hearing_slug=slug_value,
            committee_id_ext=payload.committee_id_ext,
            title=payload.title,
            date=payload.date,
            video_url=payload.video_url,
            audio_url=payload.audio_url,
            duration_ms=payload.duration_ms,
            sliq_content_id=payload.sliq_content_id,
            jurisdiction=(payload.jurisdiction or "AR").upper(),
            ingest_status="pending" if payload.transcript_source == "external" else "downloaded",
            superseded_by_hearing_id=supersede_to,
            **insert_flags,
        )
        .on_conflict_do_update(
            index_elements=["arkleg_hearing_id"],
            set_=conflict_set,
        )
    )
    await db.execute(stmt)
    if supersede_to is not None:
        log.info(
            "hearing_ready dedup: %s inserted superseded by %s (same "
            "sliq_content_id, or date/title/duration, under a different slug)",
            payload.arkleg_hearing_id,
            supersede_to,
        )
        # The duplicate may carry a link/slug the canonical row is missing —
        # COALESCE it over (fill NULLs only, never overwrite an established link).
        if resolved_meeting_id is not None or slug_value is not None:
            canonical_set: dict = {}
            if resolved_meeting_id is not None:
                canonical_set["platform_scheduled_meeting_id"] = func.coalesce(
                    Hearing.platform_scheduled_meeting_id, resolved_meeting_id
                )
            if slug_value is not None:
                canonical_set["arkleg_hearing_slug"] = func.coalesce(
                    Hearing.arkleg_hearing_slug, slug_value
                )
            await db.execute(
                update(Hearing).where(Hearing.id == supersede_to).values(**canonical_set)
            )
    await db.commit()
    created = existing_id is None

    row = (
        await db.execute(
            select(Hearing).where(Hearing.arkleg_hearing_id == payload.arkleg_hearing_id)
        )
    ).scalar_one()
    if row.superseded_by_hearing_id is None:
        await _mark_ready(db, row.id, payload)

    return HearingStateResponse(
        id=row.id,
        arkleg_hearing_id=row.arkleg_hearing_id,
        sliq_content_id=row.sliq_content_id,
        ingest_status=row.ingest_status,
        ingest_error=row.ingest_error,
        video_url=row.video_url,
        audio_url=row.audio_url,
        created=created,
    )


@router.get(
    "/hearings/by-arkleg-id/{arkleg_hearing_id}",
    response_model=HearingStateResponse,
)
async def get_hearing_by_arkleg_id(
    arkleg_hearing_id: str, db: DbSession
) -> HearingStateResponse:
    """Cheap existence check — VPS hits this before downloading to skip
    already-processed hearings."""
    row = (
        await db.execute(
            select(Hearing).where(Hearing.arkleg_hearing_id == arkleg_hearing_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return HearingStateResponse(
        id=row.id,
        arkleg_hearing_id=row.arkleg_hearing_id,
        sliq_content_id=row.sliq_content_id,
        ingest_status=row.ingest_status,
        ingest_error=row.ingest_error,
        video_url=row.video_url,
        audio_url=row.audio_url,
        created=False,
    )


class PlatformLinkPayload(BaseModel):
    platform_scheduled_meeting_id: uuid.UUID


class PlatformLinkResponse(BaseModel):
    hearing_id: uuid.UUID
    platform_scheduled_meeting_id: uuid.UUID
    changed: bool


@router.post(
    "/hearings/{hearing_id}/platform-link", response_model=PlatformLinkResponse
)
async def set_platform_link(
    hearing_id: uuid.UUID, payload: PlatformLinkPayload, db: DbSession
) -> PlatformLinkResponse:
    """Set a hearing's platform `scheduled_meetings` link.

    Called by platform-api's MS meetings sync: MS hearings land with no slug
    or platform link (no MS committee aliases exist), the platform side then
    DERIVES `scheduled_meetings` rows from this module's catalog and calls
    back here to close the join. Media never writes platform tables; platform
    never writes media tables except through this endpoint. Idempotent.
    """
    row = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    changed = row.platform_scheduled_meeting_id != payload.platform_scheduled_meeting_id
    if changed:
        row.platform_scheduled_meeting_id = payload.platform_scheduled_meeting_id
        await db.commit()
    return PlatformLinkResponse(
        hearing_id=row.id,
        platform_scheduled_meeting_id=payload.platform_scheduled_meeting_id,
        changed=changed,
    )


# ---------------------------------------------------------------------------
# v1 port endpoints
# ---------------------------------------------------------------------------


class TranscriptSegmentIn(BaseModel):
    idx: int
    start_ms: int
    end_ms: int
    text: str
    diarization_label: str | None = None
    legislator_id: uuid.UUID | None = None
    confidence: float | None = None
    source_method: str = "unknown"  # voice_match | evidence | manual | unknown
    evidence: dict | None = None
    words: list[dict] | None = None  # per-word timing [{text, start_ms, end_ms, confidence}]


class TranscriptImportPayload(BaseModel):
    arkleg_hearing_id: str
    duration_ms: int | None = None
    assemblyai_transcript_id: str | None = None
    segments: list[TranscriptSegmentIn]


class TranscriptImportResponse(BaseModel):
    hearing_id: uuid.UUID
    segments_written: int


@router.post(
    "/transcripts/import",
    response_model=TranscriptImportResponse,
    status_code=status.HTTP_200_OK,
)
async def import_transcript(
    payload: TranscriptImportPayload, db: DbSession
) -> TranscriptImportResponse:
    """Replace any existing transcript segments for this hearing with the
    payload. Idempotent: re-running the port for the same hearing yields
    the same final state.

    Requires the hearing to already exist (POST /internal/hearings/ready
    first). Returns 404 if the hearing isn't there.
    """
    hearing = (
        await db.execute(
            select(Hearing).where(
                Hearing.arkleg_hearing_id == payload.arkleg_hearing_id
            )
        )
    ).scalar_one_or_none()
    if hearing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Hearing {payload.arkleg_hearing_id!r} not found — POST /internal/hearings/ready first",
        )

    await db.execute(
        delete(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing.id)
    )

    rows = [
        {
            "hearing_id": hearing.id,
            "idx": seg.idx,
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "text": seg.text,
            "diarization_label": seg.diarization_label,
            "legislator_id": seg.legislator_id,
            "confidence": seg.confidence,
            "source_method": seg.source_method,
            "evidence": seg.evidence,
            "words": seg.words,
        }
        for seg in payload.segments
    ]
    if rows:
        await db.execute(pg_insert(TranscriptSegment), rows)

    if payload.duration_ms is not None:
        hearing.duration_ms = payload.duration_ms
    if payload.assemblyai_transcript_id is not None:
        hearing.assemblyai_transcript_id = payload.assemblyai_transcript_id
    if rows and hearing.ingest_status in ("downloaded", "pending"):
        hearing.ingest_status = "transcribing"  # not "matched" yet — speakers may be unresolved
    if rows:
        await stages.record(db, hearing.id, "transcript_ready", detail={"source": "import"})

    await db.commit()
    return TranscriptImportResponse(hearing_id=hearing.id, segments_written=len(rows))


@router.get("/recent-failures")
async def recent_failures(db: DbSession, limit: int = 20) -> list[dict]:
    """Latest failed hearings with their ingest_error text."""
    rows = (
        await db.execute(
            select(
                Hearing.id,
                Hearing.arkleg_hearing_id,
                Hearing.ingest_status_at,
                Hearing.ingest_error,
            )
            .where(Hearing.ingest_status == "failed")
            .order_by(Hearing.ingest_status_at.desc())
            .limit(limit)
        )
    ).all()
    return [
        {
            "id": str(r.id),
            "arkleg_hearing_id": r.arkleg_hearing_id,
            "ingest_status_at": r.ingest_status_at.isoformat() if r.ingest_status_at else None,
            "ingest_error": r.ingest_error,
        }
        for r in rows
    ]


@router.post("/retry-failed")
async def retry_failed(
    db: DbSession,
    limit: int = 200,
    arkleg_hearing_id: str | None = None,
    include_audio_missing: bool = False,
) -> dict:
    """Reset failed hearings so the worker re-attempts them.

    Target status is inferred from the hearing's current data:
      - has transcript segments → `transcribing` (run matching)
      - no segments → `downloaded` (run AssemblyAI submission)

    Skips hearings with `audio_missing:` error by default — those have
    no path forward without a fresh download. Set `include_audio_missing`
    to true to ignore that guard.

    If `arkleg_hearing_id` is provided, only that one is reset.
    """
    from sqlalchemy import update as sa_update

    base = select(Hearing).where(Hearing.ingest_status == "failed")
    if arkleg_hearing_id:
        base = base.where(Hearing.arkleg_hearing_id == arkleg_hearing_id)
    base = base.limit(limit)

    candidates = list((await db.execute(base)).scalars().all())
    reset_to_downloaded = 0
    reset_to_transcribing = 0
    skipped_audio_missing = 0
    for hearing in candidates:
        if not include_audio_missing and (hearing.ingest_error or "").startswith(
            "audio_missing:"
        ):
            skipped_audio_missing += 1
            continue

        seg_count = (
            await db.execute(
                select(func.count())
                .select_from(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing.id)
            )
        ).scalar_one()
        target_status = "transcribing" if seg_count > 0 else "downloaded"
        values = {"ingest_status": target_status, "ingest_error": None}
        # If retrying transcription from scratch, clear the transcript_id
        # so the worker resubmits instead of polling a stale one.
        if target_status == "downloaded":
            values["assemblyai_transcript_id"] = None
            reset_to_downloaded += 1
        else:
            reset_to_transcribing += 1
        await db.execute(
            sa_update(Hearing).where(Hearing.id == hearing.id).values(**values)
        )
    await db.commit()
    return {
        "reset_to_downloaded": reset_to_downloaded,
        "reset_to_transcribing": reset_to_transcribing,
        "skipped_audio_missing": skipped_audio_missing,
    }


class ResetForRedownloadResponse(BaseModel):
    hearing_id: uuid.UUID
    reset_to: str
    segments_deleted: int


@router.post(
    "/hearings/{hearing_id}/reset-for-redownload",
    response_model=ResetForRedownloadResponse,
)
async def reset_for_redownload(
    hearing_id: uuid.UUID, db: DbSession
) -> ResetForRedownloadResponse:
    """Wipe a hearing's DERIVED state so a freshly re-downloaded full recording is
    re-transcribed from scratch. Repairs the truncated/looped live-capture bug.

    Run this AFTER the finalized SLIQ VOD has been re-fetched (audio_url already
    points at the fresh archive). The worker then re-submits to AssemblyAI and
    re-runs the W1-W4 passes (dedup/witnesses/entities/chapters) against the full
    transcript. Clearing post_processing_flags is REQUIRED — otherwise the worker's
    `dedup_checked` gate (and siblings) short-circuit and the stale LOOP flag
    persists on the new clean recording.

    Sets ingest_status='downloaded', clears assemblyai_transcript_id + ingest_error
    + post_processing_flags, and deletes existing transcript_segments (the worker
    re-imports full-length ones on the next poll).
    """
    row = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    res = await db.execute(
        delete(TranscriptSegment).where(TranscriptSegment.hearing_id == row.id)
    )
    row.ingest_status = "downloaded"
    row.assemblyai_transcript_id = None
    row.ingest_error = None
    row.post_processing_flags = {}
    await db.commit()
    return ResetForRedownloadResponse(
        hearing_id=row.id,
        reset_to="downloaded",
        segments_deleted=res.rowcount or 0,
    )


@router.get("/stats")
async def stats(db: DbSession) -> dict:
    """Quick row-count dashboard for the backfill and worker progress."""
    by_status = (
        await db.execute(
            select(Hearing.ingest_status, func.count())
            .group_by(Hearing.ingest_status)
        )
    ).all()
    segments_total = (
        await db.execute(select(func.count()).select_from(TranscriptSegment))
    ).scalar_one()
    segments_attributed = (
        await db.execute(
            select(func.count())
            .select_from(TranscriptSegment)
            .where(TranscriptSegment.legislator_id.is_not(None))
        )
    ).scalar_one()
    profiles_total = (
        await db.execute(select(func.count()).select_from(VoiceProfile))
    ).scalar_one()
    # Stall signal for monitoring: the worker queues, visible rows only. Age is
    # from ingest_status_at (stamped at ingest, not bumped on transitions) and
    # computed in the DB so app/DB clock skew cannot distort it.
    queue_rows = (
        await db.execute(
            select(
                Hearing.ingest_status,
                func.count(),
                func.extract("epoch", func.now() - func.min(Hearing.ingest_status_at)),
                func.count(Hearing.assemblyai_transcript_id),
            )
            .where(
                Hearing.ingest_status.in_(("downloaded", "transcribing")),
                Hearing.superseded_by_hearing_id.is_(None),
            )
            .group_by(Hearing.ingest_status)
        )
    ).all()
    pipeline: dict = {
        "downloaded": {"count": 0, "oldest_age_seconds": None, "assemblyai_in_flight": 0},
        "transcribing": {"count": 0, "oldest_age_seconds": None},
    }
    for st, count, age, with_job in queue_rows:
        pipeline[st]["count"] = count
        pipeline[st]["oldest_age_seconds"] = int(age) if age is not None else None
        if st == "downloaded":
            pipeline[st]["assemblyai_in_flight"] = with_job
    return {
        "pipeline": pipeline,
        "hearings": {row[0]: row[1] for row in by_status},
        "transcript_segments": {
            "total": segments_total,
            "attributed": segments_attributed,
            "attribution_pct": (
                round(segments_attributed / segments_total * 100, 1)
                if segments_total
                else 0.0
            ),
        },
        "voice_profiles": profiles_total,
        # Post-meeting latency (stages.py): p50/p90 per stage over a week.
        "stage_latency": await stages.latency_stats(db, 7),
    }


class VoiceProfileImportPayload(BaseModel):
    legislator_id: uuid.UUID
    centroid: list[float] = Field(..., min_length=1)
    sample_count: int = 0
    notes: str | None = None


@router.post(
    "/voice-profiles/import",
    status_code=status.HTTP_200_OK,
)
async def import_voice_profile(
    payload: VoiceProfileImportPayload, db: DbSession
) -> dict:
    """UPSERT a voice profile centroid for a legislator. Replaces existing
    centroid + sample_count if a row is already present.
    """
    stmt = (
        pg_insert(VoiceProfile)
        .values(
            legislator_id=payload.legislator_id,
            centroid=payload.centroid,
            sample_count=payload.sample_count,
            notes=payload.notes,
        )
        .on_conflict_do_update(
            index_elements=["legislator_id"],
            set_={
                "centroid": payload.centroid,
                "sample_count": payload.sample_count,
                "notes": payload.notes,
            },
        )
    )
    await db.execute(stmt)
    await db.commit()
    return {
        "legislator_id": str(payload.legislator_id),
        "dim": len(payload.centroid),
        "sample_count": payload.sample_count,
    }


@router.post("/accounts/{clerk_user_id}/purge")
async def purge_account_proposals(
    clerk_user_id: Annotated[str, Path(pattern=r"^user_[A-Za-z0-9]{1,120}$")],
    db: DbSession,
    issuer: str | None = None,
) -> dict:
    """D24: a deleted account's pending proposals go; staff verdicts stay,
    anonymous. `issuer` is the account's Clerk instance (default: primary)."""
    issuer = issuer or (allowed_issuers() or [None])[0]
    if not issuer:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "no Clerk issuer configured")
    out = await purge_account(db, clerk_user_id, issuer)
    await db.commit()
    return out
