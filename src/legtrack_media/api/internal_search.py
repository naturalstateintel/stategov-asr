"""Internal search for platform-api's global search (specs/global-search.md).

POST /internal/search — called ONLY by platform-api's /api/search/global, which
has already embedded the query once and passes the vector in, so a global
search never embeds twice. Gated by the same service token as every other
/internal route (Bearer MEDIA_API_INTERNAL_TOKEN).

Returns, per requested type, two independently ranked candidate lists —
`keyword` (all query terms present, exact phrase first, then newest) and
`semantic` (cosine over segment_embeddings) — and leaves fusion to the
platform, so one RRF pass ranks every source together. Same visibility rules
as the public reads: superseded hearings never surface, replayed halves of
dedup-flagged recordings are dropped, 'ALL' spans states but never LOCAL, and
no speaker identity is served.

`speaker` (a legislator id) narrows transcripts to lines attributed to that
person under the same bar as the public transcript's names
(speakers/published.py): source_method 'speaker_v2', 'verified_auto', or 'manual' on a label
the 2026-06-02 cluster_bulk pass did not touch. A filter never reaches past
what a reader of the transcript could already see, so a legislator the
platform roster has no name for matches nothing. Moments span several voices,
so a speaker search returns none.
"""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from datetime import date as date_t
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import case, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from .. import hidden_bills, platform
from ..auth import require_internal_token
from ..config import get_settings
from ..db import get_session
from ..dedup import content_duration_ms_for, replay_start_ms
from ..models import Hearing, HearingMoment, TranscriptSegment
from ..schemas import MomentFeedItem, TranscriptSearchHit
from ..semsearch.spec import EMBED_DIMS, to_vector_literal
from ..speakers.published import AUTO_METHOD, BULK_SOURCE, VERIFIED_METHOD
from .public import _jurisdiction_clause, _moment_out, _resolve_jurisdiction, _visible
from .semantic import widen_vector_scan

router = APIRouter(dependencies=[Depends(require_internal_token)])

DbSession = Annotated[AsyncSession, Depends(get_session)]

# Moments cover a small fraction of segments, so their vector scan probes a
# fixed depth of segments (same reasoning as /moments/search-semantic).
MOMENT_SEGMENT_PROBE = 300
MAX_TERMS = 8


class InternalSearchIn(BaseModel):
    q: str = Field(..., min_length=2, max_length=500)
    # Query vector already computed by the caller; None = keyword only.
    embedding: list[float] | None = Field(
        None, min_length=EMBED_DIMS, max_length=EMBED_DIMS
    )
    # The model that produced `embedding`. Must equal this service's model or
    # the vectors are not comparable and semantic is skipped.
    model: str | None = None
    types: list[Literal["transcripts", "moments"]] = ["transcripts", "moments"]
    jurisdiction: str | None = None
    date_from: date_t | None = None
    date_to: date_t | None = None
    limit: int = Field(20, ge=1, le=100)
    # False = semantic lists only. Global search sends a keyword-only call
    # right away and a semantic-only call once the query is embedded, so the
    # keyword scans don't wait on the embedder.
    keyword: bool = True
    # Legislator id: only that person's publicly named lines (see module doc).
    speaker: uuid.UUID | None = None


class TranscriptCandidate(TranscriptSearchHit):
    # Cosine similarity for semantic candidates; None for keyword candidates.
    score: float | None = None


class MomentCandidate(MomentFeedItem):
    moment_id: int
    # Overrides MomentFeedItem.score: cosine for semantic candidates, None for
    # keyword ones (the intrinsic notability score is not a match score).
    score: float | None = None


class TranscriptLists(BaseModel):
    keyword: list[TranscriptCandidate] = []
    semantic: list[TranscriptCandidate] = []


class MomentLists(BaseModel):
    keyword: list[MomentCandidate] = []
    semantic: list[MomentCandidate] = []


class InternalSearchOut(BaseModel):
    model: str
    # Why semantic did not run (None when it did, or when no vector was sent).
    semantic_skipped: str | None = None
    transcripts: TranscriptLists | None = None
    moments: MomentLists | None = None
    # The speaker filter applied, so the caller can tell it was.
    speaker: uuid.UUID | None = None


def query_terms(q: str) -> list[str]:
    """Words of 2+ chars, de-duplicated, capped. Keyword search requires every
    term (AND); the exact phrase only orders results."""
    seen: list[str] = []
    for word in re.findall(r"[\w'.-]+", q.lower()):
        word = word.strip(".'-")
        if len(word) >= 2 and word not in seen:
            seen.append(word)
    return seen[:MAX_TERMS]


def like_pattern(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _hearing_filters(body: InternalSearchIn) -> list:
    filters = [_visible(), _jurisdiction_clause(_resolve_jurisdiction(body.jurisdiction))]
    if body.date_from:
        filters.append(Hearing.date >= body.date_from)
    if body.date_to:
        filters.append(Hearing.date <= body.date_to)
    return filters


# The public speaker-name bar as SQL over `ts` (transcript_segments).
_SPEAKER_SQL = f"""
    ts.legislator_id = CAST(:speaker AS uuid)
    AND (
        ts.source_method = '{AUTO_METHOD}' OR ts.source_method = 'verified_auto'
        OR (ts.source_method = '{VERIFIED_METHOD}' AND NOT EXISTS (
            SELECT 1 FROM speaker_confirmations sc
            WHERE sc.hearing_id = ts.hearing_id
              AND sc.diarization_label = ts.diarization_label
              AND sc.detail->>'source' = '{BULK_SOURCE}'
        ))
    )
"""


def _transcript_hit(seg_fields: dict, h: Hearing, score: float | None) -> TranscriptCandidate:
    return TranscriptCandidate(
        hearing_id=h.id,
        platform_scheduled_meeting_id=h.platform_scheduled_meeting_id,
        hearing_title=h.title,
        hearing_date=h.date,
        arkleg_hearing_id=h.arkleg_hearing_id,
        sliq_content_id=h.sliq_content_id,
        jurisdiction=h.jurisdiction,
        score=score,
        **seg_fields,
    )


def _not_replayed(start_ms: int, h: Hearing) -> bool:
    cap = replay_start_ms(h.duration_ms, h.post_processing_flags)
    return cap is None or start_ms < cap


def _speaker_filter(body: InternalSearchIn) -> list:
    if body.speaker is None:
        return []
    ts = TranscriptSegment.__table__.alias("ts")
    return [
        select(ts.c.idx)
        .where(
            ts.c.hearing_id == TranscriptSegment.hearing_id,
            ts.c.idx == TranscriptSegment.idx,
            text(_SPEAKER_SQL).bindparams(speaker=str(body.speaker)),
        )
        .exists()
    ]


async def _keyword_transcripts(
    db: AsyncSession, body: InternalSearchIn, terms: list[str]
) -> list[TranscriptCandidate]:
    if not terms:
        return []
    phrase = TranscriptSegment.text.ilike(like_pattern(body.q.strip()))
    rows = (
        await db.execute(
            select(TranscriptSegment, Hearing)
            .join(Hearing, Hearing.id == TranscriptSegment.hearing_id)
            .where(
                *[TranscriptSegment.text.ilike(like_pattern(t)) for t in terms],
                *_hearing_filters(body),
                *_speaker_filter(body),
            )
            .order_by(
                case((phrase, 0), else_=1),
                Hearing.date.desc().nullslast(),
                TranscriptSegment.idx.asc(),
            )
            .limit(body.limit * 2)
        )
    ).all()
    out = []
    for seg, h in rows:
        if not _not_replayed(seg.start_ms, h):
            continue
        out.append(
            _transcript_hit(
                {
                    "segment_idx": seg.idx,
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "text": seg.text,
                },
                h,
                None,
            )
        )
        if len(out) >= body.limit:
            break
    return out


_TRANSCRIPT_SCAN_SQL = text(
    """
    SELECT h.id AS hearing_id, h.platform_scheduled_meeting_id,
           h.title AS hearing_title, h.date AS hearing_date,
           h.arkleg_hearing_id, h.sliq_content_id, h.jurisdiction,
           h.duration_ms, h.post_processing_flags,
           ts.idx AS segment_idx, ts.start_ms, ts.end_ms, ts.text,
           1 - (se.embedding <=> CAST(:qvec AS vector)) AS score
    FROM segment_embeddings se
    JOIN transcript_segments ts
      ON ts.hearing_id = se.hearing_id AND ts.idx = se.segment_idx
    JOIN hearings h ON h.id = se.hearing_id
    WHERE se.model = :model
      AND h.superseded_by_hearing_id IS NULL
      AND ((CAST(:jurisdiction AS text) IS NULL AND h.jurisdiction <> 'LOCAL')
           OR h.jurisdiction = :jurisdiction)
      AND (CAST(:date_from AS date) IS NULL OR h.date >= :date_from)
      AND (CAST(:date_to AS date) IS NULL OR h.date <= :date_to)
    ORDER BY se.embedding <=> CAST(:qvec AS vector)
    LIMIT :probe
    """
)


# One speaker's lines are a few thousand at most: score them all exactly. The
# MATERIALIZED fence keeps the planner off the HNSW index, whose top-k would
# hold almost none of this speaker's lines.
_SPEAKER_SCAN_SQL = text(
    f"""
    WITH mine AS MATERIALIZED (
        SELECT h.id AS hearing_id, h.platform_scheduled_meeting_id,
               h.title AS hearing_title, h.date AS hearing_date,
               h.arkleg_hearing_id, h.sliq_content_id, h.jurisdiction,
               h.duration_ms, h.post_processing_flags,
               ts.idx AS segment_idx, ts.start_ms, ts.end_ms, ts.text,
               1 - (se.embedding <=> CAST(:qvec AS vector)) AS score
        FROM transcript_segments ts
        JOIN segment_embeddings se
          ON se.hearing_id = ts.hearing_id AND se.segment_idx = ts.idx
         AND se.model = :model
        JOIN hearings h ON h.id = ts.hearing_id
        WHERE {_SPEAKER_SQL}
          AND h.superseded_by_hearing_id IS NULL
          AND ((CAST(:jurisdiction AS text) IS NULL AND h.jurisdiction <> 'LOCAL')
               OR h.jurisdiction = :jurisdiction)
          AND (CAST(:date_from AS date) IS NULL OR h.date >= :date_from)
          AND (CAST(:date_to AS date) IS NULL OR h.date <= :date_to)
    )
    SELECT * FROM mine ORDER BY score DESC LIMIT :probe
    """
)


async def _semantic_transcripts(
    db: AsyncSession, body: InternalSearchIn, qvec: str, model: str
) -> list[TranscriptCandidate]:
    params = {}
    if body.speaker is not None:
        params["speaker"] = str(body.speaker)
    rows = (
        await db.execute(
            _SPEAKER_SCAN_SQL if body.speaker is not None else _TRANSCRIPT_SCAN_SQL,
            {
                "qvec": qvec,
                "model": model,
                "jurisdiction": _resolve_jurisdiction(body.jurisdiction),
                "date_from": body.date_from,
                "date_to": body.date_to,
                "probe": body.limit * 3,
                **params,
            },
        )
    ).mappings().all()
    out = []
    for row in rows:
        cap = replay_start_ms(row["duration_ms"], row["post_processing_flags"])
        if cap is not None and row["start_ms"] >= cap:
            continue
        out.append(
            TranscriptCandidate(
                hearing_id=row["hearing_id"],
                platform_scheduled_meeting_id=row["platform_scheduled_meeting_id"],
                hearing_title=row["hearing_title"],
                hearing_date=row["hearing_date"],
                arkleg_hearing_id=row["arkleg_hearing_id"],
                sliq_content_id=row["sliq_content_id"],
                segment_idx=row["segment_idx"],
                start_ms=row["start_ms"],
                end_ms=row["end_ms"],
                text=row["text"],
                jurisdiction=row["jurisdiction"],
                score=float(row["score"]),
            )
        )
        if len(out) >= body.limit:
            break
    return out


def _moment_hit(m: HearingMoment, h: Hearing, score: float | None) -> MomentCandidate:
    fields = _moment_out(m, h)
    fields.pop("score", None)
    return MomentCandidate(
        **fields,
        moment_id=m.id,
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
        score=score,
    )


async def _not_hidden():
    """Moments on an operator-hidden bill (platform hide_bill) never match."""
    return hidden_bills.visible_clause(
        HearingMoment.bill, Hearing.date, await hidden_bills.hidden_bills()
    )


async def _keyword_moments(
    db: AsyncSession, body: InternalSearchIn, terms: list[str]
) -> list[MomentCandidate]:
    if not terms:
        return []
    # Every term must appear in the moment's title or its verbatim quote.
    term_clauses = [
        HearingMoment.title.ilike(like_pattern(t)) | HearingMoment.quote.ilike(like_pattern(t))
        for t in terms
    ]
    phrase = like_pattern(body.q.strip())
    rows = (
        await db.execute(
            select(HearingMoment, Hearing)
            .join(Hearing, Hearing.id == HearingMoment.hearing_id)
            .where(*term_clauses, *_hearing_filters(body), await _not_hidden())
            .order_by(
                case(
                    (HearingMoment.title.ilike(phrase) | HearingMoment.quote.ilike(phrase), 0),
                    else_=1,
                ),
                Hearing.date.desc().nullslast(),
                HearingMoment.idx.asc(),
            )
            .limit(body.limit)
        )
    ).all()
    return [_moment_hit(m, h, None) for m, h in rows]


_MOMENT_SCAN_SQL = text(
    """
    WITH scan AS (
        SELECT se.hearing_id, se.segment_idx,
               1 - (se.embedding <=> CAST(:qvec AS vector)) AS score
        FROM segment_embeddings se
        WHERE se.model = :model
        ORDER BY se.embedding <=> CAST(:qvec AS vector)
        LIMIT :probe
    )
    SELECT m.id AS moment_id, MAX(s.score) AS score
    FROM scan s
    JOIN hearing_moments m
      ON m.hearing_id = s.hearing_id
     AND s.segment_idx BETWEEN m.seg_start_idx AND m.seg_end_idx
    GROUP BY m.id
    """
)


async def _semantic_moments(
    db: AsyncSession, body: InternalSearchIn, qvec: str, model: str
) -> list[MomentCandidate]:
    scored = (
        await db.execute(
            _MOMENT_SCAN_SQL,
            {"qvec": qvec, "model": model, "probe": MOMENT_SEGMENT_PROBE},
        )
    ).all()
    if not scored:
        return []
    scores = {mid: float(score) for mid, score in scored}
    rows = (
        await db.execute(
            select(HearingMoment, Hearing)
            .join(Hearing, Hearing.id == HearingMoment.hearing_id)
            .where(
                HearingMoment.id.in_(scores.keys()), *_hearing_filters(body), await _not_hidden()
            )
        )
    ).all()
    hits = [_moment_hit(m, h, scores[m.id]) for m, h in rows]
    hits.sort(key=lambda hit: hit.score or 0.0, reverse=True)
    return hits[: body.limit]


# The palette's whole search budget is ~1-2 s; the roster is cached, so this
# only bites on a cold process, and a miss falls back to no transcripts.
_ROSTER_DEADLINE_S = 1.0


async def _speaker_is_named(speaker: uuid.UUID) -> bool:
    """The public transcript names a legislator only when the platform roster
    gives a nonblank full_name (speakers/published.py load_namer). Filtering on
    anyone else would reveal lines the transcript leaves unnamed."""
    try:
        by_id = await asyncio.wait_for(platform.get_legislators_by_id(), _ROSTER_DEADLINE_S)
    except Exception:
        return False
    name = (by_id.get(str(speaker)) or {}).get("full_name")
    return bool(name and name.strip())


async def _in_session(bind, fn, *args, vector: bool = False):
    """One concurrent stage on its own session (a session runs one query at a
    time). Vector stages widen the HNSW scan in their own transaction first."""
    async with AsyncSession(bind=bind, expire_on_commit=False) as db:
        if vector:
            await widen_vector_scan(db)
        return await fn(db, *args)


@router.post("/search", response_model=InternalSearchOut)
async def internal_search(body: InternalSearchIn, db: DbSession) -> InternalSearchOut:
    model = get_settings().embed_model
    terms = query_terms(body.q) if body.keyword else []
    qvec: str | None = None
    skipped: str | None = None
    if body.embedding is not None:
        if body.model != model:
            skipped = f"query model {body.model!r} != media model {model!r}"
        elif not all(math.isfinite(x) for x in body.embedding):
            skipped = "query vector has non-finite values"
        else:
            qvec = to_vector_literal(body.embedding)

    async def empty() -> list:
        return []

    bind = db.bind
    want_t = "transcripts" in body.types
    named = body.speaker is None or await _speaker_is_named(body.speaker)
    want_m = "moments" in body.types and body.speaker is None
    # All four lists run concurrently, each on its own session.
    kw_t, sem_t, kw_m, sem_m = await asyncio.gather(
        _in_session(bind, _keyword_transcripts, body, terms) if want_t and named and terms else empty(),
        _in_session(bind, _semantic_transcripts, body, qvec, model, vector=True)
        if want_t and named and qvec else empty(),
        _in_session(bind, _keyword_moments, body, terms) if want_m and terms else empty(),
        _in_session(bind, _semantic_moments, body, qvec, model, vector=True) if want_m and qvec else empty(),
    )
    out = InternalSearchOut(model=model, semantic_skipped=skipped, speaker=body.speaker)
    if want_t:
        out.transcripts = TranscriptLists(keyword=kw_t, semantic=sem_t)
    if want_m:
        out.moments = MomentLists(keyword=kw_m, semantic=sem_m)
    return out
