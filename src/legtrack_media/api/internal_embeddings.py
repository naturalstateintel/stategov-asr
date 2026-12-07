"""Indexer sync endpoints (transcript side) — the Samson GPU indexer's
pull/push contract, mirroring the platform's /api/internal/embeddings*.

Mounted under /internal behind a DEDICATED indexer token
(`x-stateleg-indexer-token`, settings.embed_indexer_token) — deliberately
not the VPS worker's internal token, so the indexer box never holds
transcript-write credentials. The server decides what needs embedding —
segments ≥ MIN_SEGMENT_CHARS with no vector for the active model, or whose
text changed (sha mismatch, e.g. transcript corrections) — so the indexer
stays a stateless embed loop. Replayed-half segments of dedup-flagged
hearings ARE embedded; the search endpoint post-filters them exactly like
keyword search does (skipping them here would make `pending` re-offer them
forever).

Re-embed switch (settings.embed_requeue_before): when set, pending also hands
out segments whose vector was embedded before that time, after all new or
changed segments. A push rewrites the row with created_at=now(), so the
backlog drains once and stops.

Cost: finding a CORRECTED segment means hashing every segment's text (~16M
chars, ~0.2 s of Postgres CPU), so that sweep runs at most once per
CHANGE_SWEEP_S per process. Segments with no vector are found every poll by a
cheap anti-join that hashes only the rows it returns.
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_session
from ..semsearch.spec import EMBED_DIMS, MAX_DOC_CHARS, MIN_SEGMENT_CHARS, to_vector_literal


def require_indexer_token(
    x_stateleg_indexer_token: Annotated[str | None, Header()] = None,
) -> None:
    """503 when unconfigured (feature off), 403 on mismatch — same convention
    as the platform's embeddings_sync gate."""
    expected = get_settings().embed_indexer_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="embedding sync is not configured",
        )
    if x_stateleg_indexer_token != expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="invalid indexer token"
        )


router = APIRouter(dependencies=[Depends(require_indexer_token)])

DbSession = Annotated[AsyncSession, Depends(get_session)]


class PendingItem(BaseModel):
    hearing_id: uuid.UUID
    segment_idx: int
    content: str
    content_sha256: str


class PendingOut(BaseModel):
    model: str
    items: list[PendingItem]
    more: bool


# sha256() is a Postgres built-in (11+); computing the sha of the SAME
# truncated text we hand out keeps change detection loop-free. Newest
# hearings first so a just-transcribed hearing becomes searchable in one
# poll cycle (freshness answer: on-ingest, minutes).
_PENDING_SQL = text(
    """
    SELECT ts.hearing_id, ts.idx,
           left(ts.text, :maxc) AS content,
           encode(sha256(convert_to(left(ts.text, :maxc), 'UTF8')), 'hex') AS sha
    FROM transcript_segments ts
    JOIN hearings h ON h.id = ts.hearing_id
    LEFT JOIN segment_embeddings se
      ON se.hearing_id = ts.hearing_id AND se.segment_idx = ts.idx
     AND se.model = :model
    WHERE length(ts.text) >= :minc
      AND (
        se.id IS NULL
        OR se.content_sha256 !=
           encode(sha256(convert_to(left(ts.text, :maxc), 'UTF8')), 'hex')
      )
    ORDER BY h.date DESC NULLS LAST, ts.hearing_id, ts.idx
    LIMIT :limit
    """
)


# Cheap per-poll check: segments with no vector for the model. Only the
# returned rows are hashed.
_MISSING_SQL = text(
    """
    WITH cand AS (
        SELECT ts.hearing_id, ts.idx, h.date
        FROM transcript_segments ts
        JOIN hearings h ON h.id = ts.hearing_id
        WHERE length(ts.text) >= :minc
          AND NOT EXISTS (
            SELECT 1 FROM segment_embeddings se
            WHERE se.hearing_id = ts.hearing_id AND se.segment_idx = ts.idx
              AND se.model = :model
          )
        ORDER BY h.date DESC NULLS LAST, ts.hearing_id, ts.idx
        LIMIT :limit
    )
    SELECT c.hearing_id, c.idx,
           left(ts.text, :maxc) AS content,
           encode(sha256(convert_to(left(ts.text, :maxc), 'UTF8')), 'hex') AS sha
    FROM cand c
    JOIN transcript_segments ts ON ts.hearing_id = c.hearing_id AND ts.idx = c.idx
    ORDER BY c.date DESC NULLS LAST, c.hearing_id, c.idx
    """
)


# Re-embed switch: segments whose vector predates :before. Selected without
# hashing; the sha is of the CURRENT text, so a segment that was also
# corrected is re-embedded correctly from here too.
_REQUEUE_SQL = text(
    """
    WITH cand AS (
        SELECT se.hearing_id, se.segment_idx AS idx, h.date
        FROM segment_embeddings se
        JOIN hearings h ON h.id = se.hearing_id
        WHERE se.model = :model AND se.created_at < :before
        ORDER BY h.date DESC NULLS LAST, se.hearing_id, se.segment_idx
        LIMIT :limit
    )
    SELECT c.hearing_id, c.idx,
           left(ts.text, :maxc) AS content,
           encode(sha256(convert_to(left(ts.text, :maxc), 'UTF8')), 'hex') AS sha
    FROM cand c
    JOIN transcript_segments ts ON ts.hearing_id = c.hearing_id AND ts.idx = c.idx
    WHERE length(ts.text) >= :minc
    ORDER BY c.date DESC NULLS LAST, c.hearing_id, c.idx
    """
)

CHANGE_SWEEP_S = 900.0
_last_sweep: float | None = None


def sweep_due() -> bool:
    return _last_sweep is None or time.monotonic() - _last_sweep >= CHANGE_SWEEP_S


def sweep_done() -> None:
    global _last_sweep
    _last_sweep = time.monotonic()


@router.get("/embeddings/pending", response_model=PendingOut)
async def pending_embeddings(
    db: DbSession,
    limit: int = Query(128, ge=1, le=512),
) -> PendingOut:
    settings = get_settings()
    model = settings.embed_model
    params = {"model": model, "minc": MIN_SEGMENT_CHARS, "maxc": MAX_DOC_CHARS}
    rows = list(
        (await db.execute(_MISSING_SQL, {**params, "limit": limit})).all()
    )
    more = len(rows) >= limit
    seen = {(r[0], r[1]) for r in rows}

    def take(extra) -> None:
        for r in extra:
            if len(rows) < limit and (r[0], r[1]) not in seen:
                seen.add((r[0], r[1]))
                rows.append(r)

    # Corrected text: the full hash sweep, when due. A full page means more
    # may wait, so the sweep stays due until a poll drains it.
    if not more and sweep_due():
        changed = (await db.execute(_PENDING_SQL, {**params, "limit": limit})).all()
        take(changed)
        if len(changed) >= limit:
            more = True
        else:
            sweep_done()
    # New or changed segments first; stale vectors only fill leftover room.
    if settings.embed_requeue_before is not None and len(rows) < limit:
        room = limit - len(rows)
        requeued = (
            await db.execute(
                _REQUEUE_SQL,
                {**params, "before": settings.embed_requeue_before, "limit": room + len(rows)},
            )
        ).all()
        take(requeued)
        more = more or len(requeued) >= room + len(rows)
    items = [
        PendingItem(
            hearing_id=hid, segment_idx=idx, content=content, content_sha256=sha
        )
        for hid, idx, content, sha in rows
    ]
    return PendingOut(model=model, items=items, more=more)


class PushItem(BaseModel):
    hearing_id: uuid.UUID
    segment_idx: int
    content_sha256: str
    embedding: list[float] = Field(..., min_length=EMBED_DIMS, max_length=EMBED_DIMS)


class PushIn(BaseModel):
    model: str
    items: list[PushItem] = Field(..., max_length=512)


class PushOut(BaseModel):
    written: int


_UPSERT_SQL = text(
    """
    INSERT INTO segment_embeddings
        (hearing_id, segment_idx, content_sha256, model, embedding)
    VALUES
        (:hearing_id, :segment_idx, :sha, :model, CAST(:emb AS vector))
    ON CONFLICT ON CONSTRAINT uq_segment_embeddings_key DO UPDATE SET
        content_sha256 = EXCLUDED.content_sha256,
        embedding = EXCLUDED.embedding,
        created_at = now()
    """
)


@router.post("/embeddings", response_model=PushOut)
async def push_embeddings(payload: PushIn, db: DbSession) -> PushOut:
    for item in payload.items:
        if not all(math.isfinite(x) for x in item.embedding):
            raise HTTPException(
                status_code=422, detail="embedding contains non-finite values"
            )
    written = 0
    for item in payload.items:
        await db.execute(
            _UPSERT_SQL,
            {
                "hearing_id": item.hearing_id,
                "segment_idx": item.segment_idx,
                "sha": item.content_sha256,
                "model": payload.model,
                "emb": to_vector_literal(item.embedding),
            },
        )
        written += 1
    await db.commit()
    return PushOut(written=written)
