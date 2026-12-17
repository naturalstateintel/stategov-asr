"""Semantic transcript search — pgvector cosine retrieval over
segment_embeddings, joined back to transcript_segments/hearings.

GET /api/modules/media/transcripts/search-semantic — the transcript half of
the app's omni-search VectorProvider. Hits reuse TranscriptSearchHit (same
hearing_id/start_ms the app already cites with) plus a `score`, so
`[cite:hearing:…@ms]` tokens resolve with zero app change.

Degradation contract: 503 whenever the query can't be embedded; the app's
aggregator degrades that provider to keyword. Replayed-half segments of
dedup-flagged hearings are post-filtered exactly like keyword search.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from .. import hidden_bills
from .. import rate_limits
from ..config import get_settings
from ..db import get_session
from ..dedup import content_duration_ms_for, replay_start_ms
from ..models import Hearing, HearingMoment
from ..schemas import MomentFeedItem, TranscriptSearchHit
from ..semsearch.client import EmbedUnavailableError, embed_query
from ..semsearch.spec import to_vector_literal
from .public import (
    _moment_out,
    _resolve_jurisdiction,
)

router = APIRouter(tags=["semantic-search"])

DbSession = Annotated[AsyncSession, Depends(get_session)]

# Overshoot the vector scan so replay-filter losses still fill `limit`.
PROBE_MULTIPLIER = 3


class SemanticTranscriptHit(TranscriptSearchHit):
    # Cosine similarity (1 = identical direction). Comparable only within a
    # single model run — the app's blend pass owns cross-source ranking.
    score: float


class SemanticTranscriptSearchOut(BaseModel):
    query: str
    model: str
    hits: list[SemanticTranscriptHit]


_SEARCH_SQL = text(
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
      AND (CAST(:jurisdiction AS text) IS NULL OR h.jurisdiction = :jurisdiction)
    ORDER BY se.embedding <=> CAST(:qvec AS vector)
    LIMIT :probe
    """
)


async def widen_vector_scan(db: AsyncSession) -> None:
    """Let a filtered HNSW scan keep going until the page is full.

    pgvector's HNSW index hands back only ef_search (default 40) candidates and
    the WHERE clause filters AFTER that, so a jurisdiction/session/date filter
    can starve the result: "school vouchers" in AR returned 1 hit because the
    40 nearest title vectors were mostly MS (2026-10-20). Iterative scan
    (pgvector 0.8+) resumes the index until enough rows pass the filter;
    strict_order keeps exact distance order. Transaction-local (SET LOCAL).
    """
    await db.execute(text("SET LOCAL hnsw.ef_search = 200"))
    await db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))


SEMANTIC_SEARCH_WINDOW_S = 60.0
SEMANTIC_SEARCH_PER_IP = 60


@router.get(
    "/transcripts/search-semantic", response_model=SemanticTranscriptSearchOut
)
async def search_transcripts_semantic(
    request: Request,
    db: DbSession,
    q: str = Query(..., min_length=2, max_length=500),
    jurisdiction: str | None = Query(
        None,
        description=(
            "Two-letter state scope. Omitted = AR; pass 'ALL' to span states "
            "deliberately (same semantics as /transcripts/search)."
        ),
    ),
    limit: int = Query(10, ge=1, le=50),
) -> SemanticTranscriptSearchOut:
    rate_limits.hit(
        ("semantic_transcripts", rate_limits.client_ip(request)),
        SEMANTIC_SEARCH_WINDOW_S,
        SEMANTIC_SEARCH_PER_IP,
    )
    settings = get_settings()
    try:
        qvec = await embed_query(q)
    except EmbedUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"semantic search unavailable: {exc}",
        ) from exc

    juris = _resolve_jurisdiction(jurisdiction)
    await widen_vector_scan(db)
    rows = (
        await db.execute(
            _SEARCH_SQL,
            {
                "qvec": to_vector_literal(qvec),
                "model": settings.embed_model,
                "jurisdiction": juris,
                "probe": limit * PROBE_MULTIPLIER,
            },
        )
    ).mappings().all()

    # Replay post-filter (mirrors /transcripts/search): drop hits from the
    # duplicated half of a dedup-flagged recording.
    kept = []
    for row in rows:
        cap = replay_start_ms(row["duration_ms"], row["post_processing_flags"])
        if cap is not None and row["start_ms"] >= cap:
            continue
        kept.append(row)
        if len(kept) >= limit:
            break

    return SemanticTranscriptSearchOut(
        query=q,
        model=settings.embed_model,
        hits=[
            SemanticTranscriptHit(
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
            for row in kept
        ],
    )


# --- Moments (clip feed) semantic search ----------------------------------
# specs/omni-search-all-surfaces.md: clips as playable semantic results. A
# moment IS a span of transcript segments, so no new embeddings exist —
# matched segments map to the moment containing them (hearing + idx within
# seg_start_idx..seg_end_idx) and the moment inherits its best segment score.
# The seg span in each hit is the app's dedupe anchor (transcript hits inside
# a returned moment's span are suppressed app-side; the clip wins).

# Moments cover a small fraction of segments, so the vector scan overshoots a
# fixed probe depth rather than a multiplier of `limit` — a limit*3 probe
# would routinely find zero moments.
MOMENT_PROBE = 200


class SemanticMomentHit(MomentFeedItem):
    # Best cosine similarity among the moment's matched segments. Comparable
    # only within a single model run — the app's blend owns cross-source rank.
    score: float


class SemanticMomentSearchOut(BaseModel):
    query: str
    model: str
    hits: list[SemanticMomentHit]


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
    JOIN hearings h ON h.id = m.hearing_id
    WHERE h.superseded_by_hearing_id IS NULL
      AND (CAST(:jurisdiction AS text) IS NULL OR h.jurisdiction = :jurisdiction)
    GROUP BY m.id
    ORDER BY score DESC
    LIMIT :limit
    """
)


@router.get("/moments/search-semantic", response_model=SemanticMomentSearchOut)
async def search_moments_semantic(
    request: Request,
    db: DbSession,
    q: str = Query(..., min_length=2, max_length=500),
    jurisdiction: str | None = Query(
        None,
        description=(
            "Two-letter state scope. Omitted = AR; pass 'ALL' to span states "
            "deliberately (same semantics as /transcripts/search)."
        ),
    ),
    limit: int = Query(6, ge=1, le=25),
) -> SemanticMomentSearchOut:
    """Clip-feed moments matching the query semantically, best-first. Same
    degradation contract as transcript semantic search: 503 when the query
    can't be embedded, and the app's aggregator drops the provider quietly."""
    rate_limits.hit(
        ("semantic_moments", rate_limits.client_ip(request)),
        SEMANTIC_SEARCH_WINDOW_S,
        SEMANTIC_SEARCH_PER_IP,
    )
    settings = get_settings()
    try:
        qvec = await embed_query(q)
    except EmbedUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"semantic search unavailable: {exc}",
        ) from exc

    juris = _resolve_jurisdiction(jurisdiction)
    await widen_vector_scan(db)
    scored = (
        await db.execute(
            _MOMENT_SCAN_SQL,
            {
                "qvec": to_vector_literal(qvec),
                "model": settings.embed_model,
                "jurisdiction": juris,
                "probe": MOMENT_PROBE,
                "limit": limit,
            },
        )
    ).mappings().all()
    if not scored:
        return SemanticMomentSearchOut(
            query=q, model=settings.embed_model, hits=[]
        )

    scores = {row["moment_id"]: float(row["score"]) for row in scored}
    rows = (
        await db.execute(
            select(HearingMoment, Hearing)
            .join(Hearing, Hearing.id == HearingMoment.hearing_id)
            .where(
                HearingMoment.id.in_(scores.keys()),
                # Moments on an operator-hidden bill (platform hide_bill) never match.
                hidden_bills.visible_clause(
                    HearingMoment.bill, Hearing.date, await hidden_bills.hidden_bills()
                ),
            )
        )
    ).all()

    def hit_fields(m: HearingMoment, h: Hearing) -> dict:
        # _moment_out carries the moment's intrinsic notability as `score`;
        # the semantic contract (like the transcript twin) wants the cosine
        # similarity there instead — drop the intrinsic value.
        fields = _moment_out(m, h)
        fields.pop("score", None)
        return fields

    hits = [
        SemanticMomentHit(
            **hit_fields(m, h),
            hearing_id=h.id,
            hearing_title=h.title,
            hearing_date=h.date,
            platform_scheduled_meeting_id=h.platform_scheduled_meeting_id,
            arkleg_hearing_id=h.arkleg_hearing_id,
            sliq_content_id=h.sliq_content_id,
            video_url=h.video_url,
            duration_ms=h.duration_ms,
            content_duration_ms=content_duration_ms_for(
                h.duration_ms, h.post_processing_flags
            ),
            jurisdiction=h.jurisdiction,
            score=scores[m.id],
        )
        for m, h in rows
    ]
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return SemanticMomentSearchOut(
        query=q, model=settings.embed_model, hits=hits
    )
