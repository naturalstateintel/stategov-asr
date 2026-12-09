"""Public read endpoints — consumed by the web shell.

Transcript surface: one hearing's transcript, the hearing list, and
cross-hearing quote search. Read-only against the module's own
Postgres.

Speaker identity is served only where it clears the publish bar (D16 as
amended 2026-10-19, `speakers/published.py`): a transcript segment or turn
carries a `speaker` when a person confirmed the name or speaker ID v2 named
it at the auto tier (marked verified=false). Every other unit of speech,
and every search hit and moment, carries text, timings and an opaque
`diarization_label` only. The hearing-level scheduled facts (`chaired_by`,
`agenda[].presented_by`) come from the record, not from a voice. Full
identity is retained in the DB and served ONLY on `/admin/*`, which is how
it gets corrected.

Ungated for now (matches the slice-C scaffold). Tier-gating via
`org_modules` is wired when these surfaces get linked into a public UI.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from datetime import date as date_t
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import exists, func, join, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from .. import hidden_bills, keyframes, stages
from ..ai_content import budget as ai_budget
from ..ai_content.handoff import streak as handoff_streak
from ..auth import require_internal_token
from ..db import get_session
from ..dedup import content_duration_ms_for, replay_start_ms, trim_to_content
from ..hearing_attribution import load_hearing_attribution
from ..live_provisional import is_provisional
from ..models import (
    LOCAL_JURISDICTION,
    AiSpend,
    ExternalSpeaker,
    Hearing,
    HearingChapter,
    HearingMoment,
    HearingRecap,
    HearingStageEvent,
    HearingWitness,
    TranscriptSegment,
)
from ..schemas import (
    AiContentStatusOut,
    ChapterOut,
    ExternalSpeakerListItem,
    ExternalSpeakersOut,
    HearingChaptersOut,
    HearingListItem,
    HearingListOut,
    HearingMomentsOut,
    HearingRecapOut,
    HearingTranscriptOut,
    HearingWitnessesOut,
    MomentFeedItem,
    MomentOut,
    MomentsFeedOut,
    TranscriptSearchHit,
    TranscriptSearchOut,
    TranscriptSegmentOut,
    TranscriptTurnOut,
    WitnessOut,
)
from ..speakers.published import load_namer
from ..speakers.turns import group_into_turns

router = APIRouter()

DbSession = Annotated[AsyncSession, Depends(get_session)]


def _visible() -> object:
    """Public reads never show superseded duplicate rows (0021): the VPS slug
    inconsistency can insert two Hearing rows for one physical hearing; the
    loser carries superseded_by_hearing_id and vanishes from every surface."""
    return Hearing.superseded_by_hearing_id.is_(None)


_UPDATED_SINCE_DOC = (
    "ISO timestamp: only hearings that changed at or after it (a pipeline stage, "
    "new moments or recap, or a new row). Pass a previous response's `as_of`."
)


def _parse_updated_since(value: str | None) -> datetime | None:
    if value is None or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        ts = datetime.fromisoformat(raw)
    except ValueError:
        raise HTTPException(
            status_code=422, detail="updated_since must be an ISO timestamp"
        ) from None
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)


def _changed_since(ts: datetime):
    """A hearing that moved at or after `ts`: a stage event (stages.py), its
    moments or recap written, or the row itself ingested."""
    # Aliased, so the moments feed (which already selects HearingMoment) still
    # gets a real subquery rather than one correlated away to nothing.
    ev, mo, rc = aliased(HearingStageEvent), aliased(HearingMoment), aliased(HearingRecap)
    return or_(
        Hearing.ingest_status_at >= ts,
        exists().where(ev.hearing_id == Hearing.id, ev.at >= ts),
        exists().where(mo.hearing_id == Hearing.id, mo.generated_at >= ts),
        exists().where(rc.hearing_id == Hearing.id, rc.generated_at >= ts),
    )


async def _get_visible_hearing(db: AsyncSession, hearing_id: uuid.UUID) -> Hearing | None:
    """Load a hearing, following the supersede pointer to the canonical row.

    A GET on a superseded id self-heals — deep links (app watchlists, saved
    clips, share URLs) minted against the duplicate keep working and serve the
    canonical row's data. Hop-capped defensively; chains are single-hop in
    practice."""
    hearing = (
        await db.execute(select(Hearing).where(Hearing.id == hearing_id))
    ).scalar_one_or_none()
    hops = 0
    while hearing is not None and hearing.superseded_by_hearing_id is not None and hops < 5:
        hearing = (
            await db.execute(select(Hearing).where(Hearing.id == hearing.superseded_by_hearing_id))
        ).scalar_one_or_none()
        hops += 1
    return hearing


@router.get("/hearings/{hearing_id}/transcript", response_model=HearingTranscriptOut)
async def get_transcript(
    hearing_id: uuid.UUID,
    db: DbSession,
    shape: str = Query(
        "raw",
        pattern="^(raw|turns)$",
        description="'raw' = one item per utterance (default); 'turns' = "
        "consecutive same-speaker utterances grouped into reader-sized paragraphs.",
    ),
) -> HearingTranscriptOut:
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    segments = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing.id)
                .order_by(TranscriptSegment.idx.asc())
            )
        )
        .scalars()
        .all()
    )
    # Doubled recording (dedup-flagged): hide the replayed half so the reader
    # doesn't show every line twice and a transcript click can't seek past the
    # real end of the content. Rows are kept (flag-never-delete) — this is a
    # read-time trim; turns below are grouped from the trimmed list.
    segments = trim_to_content(segments, hearing.duration_ms, hearing.post_processing_flags)
    # Turns are computed on the fly from the loaded segments (same pure grouping
    # the worker persists into transcript_turns), so this works before any
    # backfill. Raw segments are always returned too, for drill-down.
    # Grouping still keys on the retained internal attribution (legislator /
    # external speaker / diarization label / source method). Only a name that
    # clears the publish bar is served, as `speaker`.
    speaker_of = await load_namer(db, hearing.id, segments)
    turns_out: list[TranscriptTurnOut] | None = None
    if shape == "turns":
        turns_out = [
            TranscriptTurnOut(
                turn_index=t.turn_index,
                start_ms=t.start_ms,
                end_ms=t.end_ms,
                text=t.text,
                diarization_label=t.diarization_label,
                utterance_count=t.utterance_count,
                speaker=speaker_of(t.legislator_id, t.external_speaker_id, t.source_method, t.diarization_label),
            )
            for t in group_into_turns(segments)
        ]

    # De-duplicated content length: if the dedup flagger marked this recording as
    # doubled, clamp to the loop point (where the replay begins) so the player can
    # hide the repeat. Equals duration_ms otherwise.
    content_duration_ms = content_duration_ms_for(
        hearing.duration_ms, hearing.post_processing_flags
    )

    # Hearing-level attribution (chair as of this date, per-item presenting
    # sponsor), derived from platform reads at request time. Purely additive:
    # the loader never raises and is capped by its own deadline, so a platform
    # outage yields an undecorated but otherwise identical transcript rather
    # than a 500 or a slow read. An undecorated agenda is null, not empty —
    # "we could not establish it" is a different claim than "there was none".
    attribution = await load_hearing_attribution(hearing)

    # Live-capture segments (live_provisional.py) run on the capture clock, not the
    # recording's, so no player URL is served beside them: a click must not seek wrong.
    provisional = is_provisional(hearing.post_processing_flags)

    return HearingTranscriptOut(
        hearing_id=hearing.id,
        platform_scheduled_meeting_id=hearing.platform_scheduled_meeting_id,
        arkleg_hearing_id=hearing.arkleg_hearing_id,
        sliq_content_id=hearing.sliq_content_id,
        title=hearing.title,
        date=hearing.date,
        video_url=None if provisional else hearing.video_url,
        audio_url=None if provisional else hearing.audio_url,
        duration_ms=hearing.duration_ms,
        content_duration_ms=content_duration_ms,
        ingest_status=hearing.ingest_status,
        transcript_provisional=provisional,
        jurisdiction=hearing.jurisdiction,
        # The legacy uncited recap is never served (specs/core-ai-content.md).
        summary=None,
        summary_model=None,
        summary_generated_at=None,
        segment_count=len(segments),
        segments=[
            TranscriptSegmentOut(
                idx=s.idx,
                start_ms=s.start_ms,
                end_ms=s.end_ms,
                text=s.text,
                diarization_label=s.diarization_label,
                words=s.words,
                speaker=speaker_of(s.legislator_id, s.external_speaker_id, s.source_method, s.diarization_label),
            )
            for s in segments
        ],
        turns=turns_out,
        chaired_by=attribution.chaired_by,
        agenda=attribution.agenda,
    )


@router.get("/hearings/{hearing_id}/witnesses", response_model=HearingWitnessesOut)
async def get_witnesses(hearing_id: uuid.UUID, db: DbSession) -> HearingWitnessesOut:
    """Registered witnesses for a hearing, ordered by SLIQ agenda position.

    404 if the hearing is unknown; an empty list (not 404) when the hearing has
    no captured witnesses — so the consumer rail can hide-not-fake.
    """
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    rows = list(
        (
            await db.execute(
                select(HearingWitness)
                .where(HearingWitness.hearing_id == hearing.id)
                .order_by(HearingWitness.agenda_position.asc(), HearingWitness.id.asc())
            )
        )
        .scalars()
        .all()
    )
    return HearingWitnessesOut(
        hearing_id=hearing.id,
        witnesses=[
            WitnessOut(
                name=w.name,
                title=w.title,
                org=w.org,
                start_seconds=w.start_seconds,
                raw_text=w.raw_text,
            )
            for w in rows
        ],
    )


@router.get("/hearings/{hearing_id}/chapters", response_model=HearingChaptersOut)
async def get_chapters(hearing_id: uuid.UUID, db: DbSession) -> HearingChaptersOut:
    """Stored topic chapters for a hearing, ordered by idx. `rationale` is omitted.

    404 if the hearing is unknown; an empty list (not 404) when it has no stored
    chapters — so the consumer can fall back to the SLIQ agenda and hide-not-fake.
    """
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    rows = list(
        (
            await db.execute(
                select(HearingChapter)
                .where(HearingChapter.hearing_id == hearing.id)
                .order_by(HearingChapter.idx.asc())
            )
        ).scalars()
    )
    # A chapter on an operator-hidden bill (platform hide_bill) is left out.
    hidden = await hidden_bills.hidden_bills()
    rows = [c for c in rows if not hidden_bills.is_hidden(c.bill, hearing.date, hidden)]
    return HearingChaptersOut(
        hearing_id=hearing.id,
        chapters=[
            ChapterOut(
                idx=c.idx,
                label=c.label,
                bill=c.bill,
                offset_seconds=c.offset_s,
                source=c.source,
                model=c.model,
                confidence=c.confidence,
            )
            for c in rows
        ],
    )


def _thumb(m: HearingMoment, hearing: Hearing | None) -> str | None:
    """The moment's keyframe still (keyframes.py), or None without a playable
    recording. A path on this API, made absolute when MEDIA_PUBLIC_BASE_URL is
    set so a consumer on another host (the-clip-api, the app) can load it."""
    if hearing is None or not keyframes.playable(hearing.video_url, hearing.post_processing_flags):
        return None
    return keyframes.url_for(hearing.id, m.idx)


def _moment_out(m: HearingMoment, hearing: Hearing | None = None) -> dict:
    """Shared field mapping for MomentOut / MomentFeedItem. `why` stays
    server-side (rationale, never user-facing — mirrors chapters).

    Speaker identity is deliberately absent: the moment row still carries a
    legislator / external speaker id for internal use, but a moment is a clip
    of voice-attributed transcript and inferred identity is never served."""
    return {
        "idx": m.idx,
        "start_ms": m.start_ms,
        "end_ms": m.end_ms,
        "seg_start_idx": m.seg_start_idx,
        "seg_end_idx": m.seg_end_idx,
        "title": m.title,
        "kind": m.kind,
        "bill": m.bill,
        "disposition": m.disposition,
        "quote": m.quote,
        "score": m.score,
        "model": m.model,
        "generated_at": m.generated_at,
        "framing_status": m.framing_status,
        "crop_center_x": m.crop_center_x,
        "framing_confidence": m.framing_confidence,
        "thumbnail_url": _thumb(m, hearing),
    }


@router.get("/hearings/{hearing_id}/moments", response_model=HearingMomentsOut)
async def get_moments(hearing_id: uuid.UUID, db: DbSession) -> HearingMomentsOut:
    """Stored clip-feed moments for a hearing, ordered by idx (start_ms order).

    404 if the hearing is unknown; an empty list (not 404) when it has no
    generated moments yet — so the consumer can hide-not-fake."""
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    rows = list(
        (
            await db.execute(
                select(HearingMoment)
                .where(HearingMoment.hearing_id == hearing.id)
                .order_by(HearingMoment.idx.asc())
            )
        ).scalars()
    )
    # A moment on an operator-hidden bill (platform hide_bill) is left out.
    hidden = await hidden_bills.hidden_bills()
    rows = [m for m in rows if not hidden_bills.is_hidden(m.bill, hearing.date, hidden)]
    return HearingMomentsOut(
        hearing_id=hearing.id,
        moments=[MomentOut(**_moment_out(m, hearing)) for m in rows],
    )


@router.get("/hearings/{hearing_id}/moments/{idx}/keyframe.jpg")
async def get_moment_keyframe(hearing_id: uuid.UUID, idx: int, db: DbSession) -> Response:
    """One still of a moment, cut from the hearing's recording (keyframes.py).
    404 when the hearing, the moment or a playable recording is missing."""
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None or not keyframes.playable(hearing.video_url, hearing.post_processing_flags):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    m = (
        await db.execute(
            select(HearingMoment).where(HearingMoment.hearing_id == hearing.id, HearingMoment.idx == idx)
        )
    ).scalar_one_or_none()
    if m is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    jpg = await keyframes.grab(hearing.video_url or "", keyframes.frame_at(m.start_ms, m.end_ms))
    if jpg is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=2592000, immutable"},
    )


@router.get(
    "/hearings/{hearing_id}/stages",
    dependencies=[Depends(require_internal_token)],
)
async def get_stages(hearing_id: uuid.UUID, db: DbSession) -> dict:
    """Operator view of one hearing's post-meeting stages (stages.py), each with
    when it was first reached and seconds since the hearing's anchor. Service
    token only. 404 for an unknown hearing."""
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    events = await stages.for_hearing(db, hearing.id)
    by_stage = {e["stage"]: e["at"] for e in events}
    anchor = by_stage.get("live_ended") or (min(by_stage.values()) if by_stage else None)
    return {
        "hearing_id": str(hearing.id),
        "ingest_status": hearing.ingest_status,
        "stages": [
            {
                "stage": e["stage"],
                "at": e["at"].isoformat(),
                "seconds_since_anchor": (
                    round((e["at"] - anchor).total_seconds(), 1) if anchor else None
                ),
                "detail": e["detail"],
            }
            for e in events
        ],
        "missing": [s for s in stages.STAGE_ORDER if s not in by_stage],
    }


@router.get("/hearings/{hearing_id}/recap", response_model=HearingRecapOut)
async def get_recap(hearing_id: uuid.UUID, db: DbSession) -> HearingRecapOut:
    """The hearing's cited AI recap (specs/core-ai-content.md). Every sentence
    cites the transcript segments it came from, with seek timestamps. 404 if
    the hearing is unknown; empty `sentences` when there is no recap, so the
    reader shows nothing. LOCAL meetings never have one."""
    hearing = await _get_visible_hearing(db, hearing_id)
    if hearing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    recap = (
        await db.execute(select(HearingRecap).where(HearingRecap.hearing_id == hearing.id))
    ).scalar_one_or_none()
    if recap is None or hearing.jurisdiction == LOCAL_JURISDICTION:
        return HearingRecapOut(hearing_id=hearing.id, sentences=[])
    # Defensive: never serve a sentence without a citation.
    sentences = [s for s in (recap.sentences or []) if s.get("text") and s.get("citations")]
    return HearingRecapOut(
        hearing_id=hearing.id,
        generated_at=recap.generated_at,
        model=recap.model,
        sentences=sentences,
    )


@router.get("/ai/status", response_model=AiContentStatusOut)
async def ai_content_status(db: DbSession) -> AiContentStatusOut:
    """Ops status for the hearing recaps and moments pass: this week's spend
    against its budget (status ok | near | exhausted) and the moments hand-off
    streak. No secrets and no transcript content."""
    state = await ai_budget.load_state(db)
    return AiContentStatusOut(
        budget=state.as_dict(),
        handoff=await handoff_streak(db),
        last_call_at=(await db.execute(
            select(func.max(AiSpend.created_at)).where(AiSpend.feature == ai_budget.FEATURE)
        )).scalar_one(),
    )


@router.get("/moments", response_model=MomentsFeedOut)
async def list_moments(
    db: DbSession,
    since: str | None = Query(
        None,
        description="ISO date (YYYY-MM-DD): only moments from hearings on/after it.",
    ),
    bill: str | None = Query(
        None,
        min_length=2,
        description="Exact bill token as stored (e.g. 'HB1004'), case-insensitive.",
    ),
    jurisdiction: str | None = Query(
        None,
        description="Two-letter state scope. Omitted = AR; 'ALL' spans states.",
    ),
    updated_since: str | None = Query(None, description=_UPDATED_SINCE_DOC),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> MomentsFeedOut:
    """Cross-hearing moment feed source, newest hearings first then by score.
    Each row inlines its hearing context (video_url etc.) so a feed assembler
    needs one query, mirroring /transcripts/search."""
    # Filtering the feed by speaker is gone, not narrowed (D16): the only
    # attribution available here is voice-inferred, so offering it would be
    # serving the identity by another route.
    filters = [
        # Moments on an operator-hidden bill (platform hide_bill) never list.
        hidden_bills.visible_clause(
            HearingMoment.bill, Hearing.date, await hidden_bills.hidden_bills()
        )
    ]
    if bill is not None:
        filters.append(func.lower(HearingMoment.bill) == bill.strip().lower())

    hearing_filters = [_visible()]
    hearing_filters.append(_jurisdiction_clause(_resolve_jurisdiction(jurisdiction)))
    if since is not None and since.strip():
        try:
            since_date = date_t.fromisoformat(since.strip())
        except ValueError:
            raise HTTPException(status_code=422, detail="since must be an ISO date (YYYY-MM-DD)") from None
        hearing_filters.append(Hearing.date >= since_date)
    as_of = datetime.now(UTC)
    changed_ts = _parse_updated_since(updated_since)
    if changed_ts is not None:
        hearing_filters.append(_changed_since(changed_ts))

    joined = (
        select(HearingMoment, Hearing)
        .join(Hearing, Hearing.id == HearingMoment.hearing_id)
        .where(*filters, *hearing_filters)
    )
    total = (
        await db.execute(
            select(func.count())
            .select_from(join(HearingMoment, Hearing, Hearing.id == HearingMoment.hearing_id))
            .where(*filters, *hearing_filters)
        )
    ).scalar_one()
    rows = (
        await db.execute(
            joined.order_by(
                Hearing.date.desc().nullslast(),
                HearingMoment.score.desc(),
                HearingMoment.idx.asc(),
            )
            .limit(limit)
            .offset(offset)
        )
    ).all()

    return MomentsFeedOut(
        total=total,
        as_of=as_of,
        moments=[
            MomentFeedItem(
                **_moment_out(m, h),
                hearing_id=h.id,
                hearing_title=h.title,
                hearing_date=h.date,
                platform_scheduled_meeting_id=h.platform_scheduled_meeting_id,
                arkleg_hearing_id=h.arkleg_hearing_id,
                sliq_content_id=h.sliq_content_id,
                video_url=h.video_url,
                duration_ms=h.duration_ms,
                content_duration_ms=content_duration_ms_for(h.duration_ms, h.post_processing_flags),
                jurisdiction=h.jurisdiction,
            )
            for m, h in rows
        ],
    )


def _resolve_jurisdiction(value: str | None) -> str | None:
    """Public read scoping, mirroring platform-api's convention exactly:
    omitted ⇒ 'AR' (the safe default — existing consumers were built
    AR-only, and cross-state bleed is the #1 trust failure mode); 'ALL'
    (case-insensitive) ⇒ None = span states; anything else ⇒ exact
    uppercased match."""
    if value is None or not value.strip():
        return "AR"
    v = value.strip().upper()
    return None if v == "ALL" else v


def _jurisdiction_clause(juris: str | None):
    """Filter for a resolved jurisdiction. 'ALL' spans the states but never
    includes LOCAL hearings (city, county and school meetings sent in by The
    Docket); those are read only by asking for LOCAL or by hearing id."""
    if juris is None:
        return Hearing.jurisdiction != LOCAL_JURISDICTION
    return Hearing.jurisdiction == juris


@router.get("/hearings", response_model=HearingListOut)
async def list_hearings(
    db: DbSession,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    status_filter: str | None = Query(None, alias="status"),
    jurisdiction: str | None = Query(
        None,
        description="Two-letter state scope. Omitted = AR; 'ALL' spans states.",
    ),
    include_summary: bool = Query(
        False,
        description=(
            "Retired: the legacy uncited recap is no longer served, so the "
            "summary fields stay null either way. Use has_recap and "
            "GET /hearings/{id}/recap."
        ),
    ),
    updated_since: str | None = Query(None, description=_UPDATED_SINCE_DOC),
) -> HearingListOut:
    # bill_id filtering is intentionally not offered — the hearing->bill
    # cross-reference lives in platform `committee_agendas` and isn't
    # joined here yet. Add when that linkage surfaces in the module.
    seg_count = (
        select(
            TranscriptSegment.hearing_id.label("hid"),
            func.count(TranscriptSegment.id).label("n"),
        )
        .group_by(TranscriptSegment.hearing_id)
        .subquery()
    )
    moment_count = (
        select(
            HearingMoment.hearing_id.label("hid"),
            func.count(HearingMoment.id).label("n"),
        )
        .group_by(HearingMoment.hearing_id)
        .subquery()
    )

    base = (
        select(
            Hearing,
            func.coalesce(seg_count.c.n, 0),
            func.coalesce(moment_count.c.n, 0),
            HearingRecap.id.is_not(None),
        )
        .outerjoin(seg_count, seg_count.c.hid == Hearing.id)
        .outerjoin(moment_count, moment_count.c.hid == Hearing.id)
        .outerjoin(HearingRecap, HearingRecap.hearing_id == Hearing.id)
        .where(_visible())
    )
    count_stmt = select(func.count()).select_from(Hearing).where(_visible())
    juris_clause = _jurisdiction_clause(_resolve_jurisdiction(jurisdiction))
    base = base.where(juris_clause)
    count_stmt = count_stmt.where(juris_clause)
    if status_filter:
        base = base.where(Hearing.ingest_status == status_filter)
        count_stmt = count_stmt.where(Hearing.ingest_status == status_filter)
    as_of = datetime.now(UTC)
    changed_ts = _parse_updated_since(updated_since)
    if changed_ts is not None:
        base = base.where(_changed_since(changed_ts))
        count_stmt = count_stmt.where(_changed_since(changed_ts))

    total = (await db.execute(count_stmt)).scalar_one()
    rows = (
        await db.execute(
            base.order_by(Hearing.date.desc().nullslast(), Hearing.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()

    return HearingListOut(
        total=total,
        as_of=as_of,
        hearings=[
            HearingListItem(
                hearing_id=h.id,
                platform_scheduled_meeting_id=h.platform_scheduled_meeting_id,
                arkleg_hearing_id=h.arkleg_hearing_id,
                sliq_content_id=h.sliq_content_id,
                title=h.title,
                date=h.date,
                ingest_status=h.ingest_status,
                duration_ms=h.duration_ms,
                content_duration_ms=content_duration_ms_for(h.duration_ms, h.post_processing_flags),
                jurisdiction=h.jurisdiction,
                segment_count=n,
                has_transcript=n > 0,
                transcript_provisional=is_provisional(h.post_processing_flags),
                has_video=bool(h.video_url) and not is_provisional(h.post_processing_flags),
                ingest_status_at=h.ingest_status_at,
                has_summary=False,
                summary=None,
                summary_model=None,
                summary_generated_at=None,
                has_moments=mn > 0,
                has_recap=bool(has_recap),
            )
            for h, n, mn, has_recap in rows
        ],
    )


@router.get("/transcripts/search", response_model=TranscriptSearchOut)
async def search_transcripts(
    db: DbSession,
    q: str = Query(..., min_length=2, description="Case-insensitive substring on segment text"),
    limit: int = Query(50, ge=1, le=200),
    jurisdiction: str | None = Query(
        None,
        description=(
            "Two-letter state scope. Omitted = AR — bill numbers repeat across "
            "states ('HB 1001' exists in AR and MS), so spanning states must be "
            "a deliberate 'ALL', never the default."
        ),
    ),
) -> TranscriptSearchOut:
    # `q` is required — search by legislator is gone (D16), not narrowed, and an
    # unfiltered scan of every segment is never what the caller wants. FastAPI
    # raises the 422 for a missing `q`; no hand-rolled guard.
    filters = [TranscriptSegment.text.ilike(f"%{q}%")]

    hearing_filters = [_visible(), _jurisdiction_clause(_resolve_jurisdiction(jurisdiction))]

    joined = (
        select(TranscriptSegment, Hearing)
        .join(Hearing, Hearing.id == TranscriptSegment.hearing_id)
        .where(*filters, *hearing_filters)
    )
    total = (
        await db.execute(
            select(func.count())
            .select_from(
                join(TranscriptSegment, Hearing, Hearing.id == TranscriptSegment.hearing_id)
            )
            .where(*filters, *hearing_filters)
        )
    ).scalar_one()
    rows = (
        await db.execute(
            joined.order_by(Hearing.date.desc().nullslast(), TranscriptSegment.idx.asc()).limit(
                limit
            )
        )
    ).all()

    # Doubled recordings (dedup-flagged): drop hits from the replayed half —
    # they duplicate first-half quotes and their timestamps point past the real
    # end of the content. `total` stays the raw match count (the flags live in
    # JSON, so SQL can't cheaply exclude them); it may overcount on flagged
    # hearings, which is acceptable for a result-count display.
    rows = [
        (seg, h)
        for seg, h in rows
        if (cap := replay_start_ms(h.duration_ms, h.post_processing_flags)) is None
        or seg.start_ms < cap
    ]

    return TranscriptSearchOut(
        query=q,
        total=total,
        hits=[
            TranscriptSearchHit(
                hearing_id=h.id,
                platform_scheduled_meeting_id=h.platform_scheduled_meeting_id,
                hearing_title=h.title,
                hearing_date=h.date,
                arkleg_hearing_id=h.arkleg_hearing_id,
                sliq_content_id=h.sliq_content_id,
                segment_idx=seg.idx,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                text=seg.text,
                jurisdiction=h.jurisdiction,
            )
            for seg, h in rows
        ],
    )


@router.get("/external-speakers", response_model=ExternalSpeakersOut)
async def list_external_speakers(
    db: DbSession,
    q: str | None = Query(
        None, min_length=2, description="Case-insensitive substring on display name"
    ),
    limit: int = Query(200, ge=1, le=500),
) -> ExternalSpeakersOut:
    """Known non-legislator speakers (witnesses, agency officials, lobbyists,
    citizens) previously identified by operators or the voice pipeline. Names
    only. Feeds the CORRECTION DIALOG so an already-created speaker is findable
    instead of looking like they need to be created again.

    This is a flat directory, not attribution: it maps nobody to a hearing, a
    segment or a turn, so it cannot be used to put a name back on a transcript.
    Story 1.3 removed speaker names from every transcript payload, so the old
    "these names are public anyway" rationale for keeping this ungated no longer
    holds — see deferred-work.md."""
    base = select(ExternalSpeaker.id, ExternalSpeaker.display_name, ExternalSpeaker.kind)
    count_stmt = select(func.count()).select_from(ExternalSpeaker)
    if q is not None:
        cond = ExternalSpeaker.display_name.ilike(f"%{q}%")
        base = base.where(cond)
        count_stmt = count_stmt.where(cond)
    total = (await db.execute(count_stmt)).scalar_one()
    rows = (await db.execute(base.order_by(ExternalSpeaker.display_name.asc()).limit(limit))).all()
    return ExternalSpeakersOut(
        speakers=[
            ExternalSpeakerListItem(external_speaker_id=i, display_name=n, kind=k)
            for i, n, k in rows
        ],
        total=total,
    )
