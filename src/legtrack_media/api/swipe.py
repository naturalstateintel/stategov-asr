"""Swipe review endpoints.

- Admin (`/api/modules/media/admin/swipe/*`): the cluster-review /swipe page.
  Rename and entity verdicts are owner-only (swipe.may_decide).
- Reader (`/api/modules/media/speaker-proposals`): The Floor sends a signed-in
  firm reader's rename here as a proposal. It reaches the transcript only when a
  reviewer confirms its card (specs/shared-speaker-corrections.md).

Reader contract (every route: a Clerk session token from an allowlisted
issuer, whose active org holds firm access; 401 not signed in, 403
`firm_required`, 503 when the firm check cannot answer):

- POST `{hearing_id, segments: int[], scope, name?, legislator_id?,
  not_this_person?}` -> `{"id", "status"}`; 201 pending, 202 paused, 429
  `{"detail": {"error": "rate_limited"}}`. `hearing_id` is the core media hearing
  uuid. One proposal, one card, one verdict for all the segments, in that
  hearing only. `segment: int` is still accepted for one segment.
- GET `?hearing_id=` -> `{"proposals": [{id, segment_idxs, scope, name,
  legislator_id, not_this_person, status, created_at}]}`, oldest first, the
  caller's own only. status: pending | paused | accepted | not_accepted |
  withdrawn.
- DELETE `/{id}` -> 204; 404 not the caller's; 409 already decided.
"""
from __future__ import annotations

import logging
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .. import swipe
from ..auth import FirmReader, require_admin, require_firm_reader
from ..db import get_session
from ..models import ReviewCard, SpeakerProposal

log = logging.getLogger(__name__)

router = APIRouter()
reader_router = APIRouter()
DbSession = Annotated[AsyncSession, Depends(get_session)]
Admin = Annotated[str, Depends(require_admin)]
Reader = Annotated[FirmReader, Depends(require_firm_reader)]


@router.get("/swipe/decks")
async def decks(db: DbSession, email: Admin) -> dict:
    try:
        await swipe.sync_all(db)
        await db.commit()
    except Exception:
        # A failed refresh must not hide the cards already queued.
        log.exception("swipe: deck sync failed")
        await db.rollback()
    counts = await swipe.deck_counts(db)
    return {
        "me": email,
        "decks": [
            {"key": d.key, "label": d.label, "can_decide": swipe.may_decide(d.key, email), **counts[d.key]}
            for d in swipe.DECKS.values()
        ],
    }


@router.get("/swipe/cards")
async def cards(
    db: DbSession,
    email: Admin,
    deck: str,
    limit: Annotated[int, Query(ge=1, le=10)] = 4,
    exclude: Annotated[str, Query(max_length=400)] = "",
) -> dict:
    if deck not in swipe.DECKS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown deck")
    skip = [int(x) for x in exclude.split(",") if x.strip().isdigit()]
    out = await swipe.next_cards(db, deck, limit=limit, exclude=skip)
    await db.commit()
    return {"cards": out}


class VerdictIn(BaseModel):
    verdict: Literal["confirm", "reject", "skip"]


@router.post("/swipe/cards/{card_id}/verdict")
async def verdict(card_id: int, body: VerdictIn, db: DbSession, email: Admin) -> dict:
    try:
        card = await swipe.apply_verdict(db, card_id, body.verdict, email)
    except PermissionError as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e)) from e
    except swipe.VerdictError as e:
        await db.commit()  # keep a stale mark, if one was made
        raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
    await db.commit()
    return {"id": card.id, "status": card.status}


@router.post("/swipe/undo")
async def undo(db: DbSession, email: Admin) -> dict:
    try:
        card = await swipe.undo_last(db, email)
    except swipe.VerdictError as e:
        await db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
    await db.commit()
    rendered = await swipe.render_cards(db, [card])
    await db.commit()
    return {"id": card.id, "deck": card.deck, "card": rendered[0] if rendered else None}


@router.post("/swipe/decks/{deck}/unsure")
async def requeue_unsure(deck: str, db: DbSession, email: Admin) -> dict:
    """Put this deck's skipped (unsure) cards back in line."""
    if deck not in swipe.DECKS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown deck")
    res = await db.execute(update(ReviewCard).where(ReviewCard.deck == deck, ReviewCard.status == "skipped")
                           .values(status="pending", verdict_by=None, verdict_at=None))
    await db.commit()
    return {"requeued": res.rowcount}


# ---------------------------------------------------------------------------
# Reader proposals
# ---------------------------------------------------------------------------


class ProposalIn(BaseModel):
    hearing_id: uuid.UUID  # the core media hearing uuid (the Floor's substrateMediaId)
    segments: list[Annotated[int, Field(ge=0)]] | None = Field(default=None, min_length=1,
                                                               max_length=swipe.MAX_PROPOSAL_SEGMENTS)
    segment: int | None = Field(default=None, ge=0)  # one segment; kept for older callers
    scope: Literal["segment", "speaker"] = "segment"
    name: str | None = Field(default=None, max_length=80)
    legislator_id: uuid.UUID | None = None
    not_this_person: bool = False

    @model_validator(mode="after")
    def _one_of(self) -> ProposalIn:
        if not self.segments and self.segment is None:
            raise ValueError("segments is required")
        return self


PUBLIC_STATUS = {"rejected": "not_accepted", "stale": "not_accepted"}


@reader_router.post("/speaker-proposals", status_code=status.HTTP_201_CREATED)
async def propose(body: ProposalIn, response: Response, db: DbSession, user: Reader) -> dict:
    try:
        prop = await swipe.create_proposal(
            db, proposer=user.user_id, proposer_issuer=user.issuer, proposer_org=user.org_id,
            hearing_id=body.hearing_id, segments=body.segments, segment=body.segment,
            scope=body.scope, name=body.name, legislator_id=body.legislator_id,
            not_this_person=body.not_this_person)
    except swipe.ProposalLimit as e:
        await db.rollback()
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, {"error": "rate_limited"}) from e
    except LookupError as e:
        await db.rollback()
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    except ValueError as e:
        await db.rollback()
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e
    await db.commit()
    if prop.status == "paused":
        response.status_code = status.HTTP_202_ACCEPTED
    return {"id": str(prop.id), "status": PUBLIC_STATUS.get(prop.status, prop.status)}


@reader_router.delete("/speaker-proposals/{proposal_id}", status_code=status.HTTP_204_NO_CONTENT)
async def withdraw(proposal_id: uuid.UUID, db: DbSession, user: Reader) -> Response:
    try:
        ok = await swipe.withdraw_proposal(db, user.user_id, proposal_id, user.issuer)
    except swipe.VerdictError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such proposal")
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@reader_router.get("/speaker-proposals")
async def my_proposals(hearing_id: uuid.UUID, db: DbSession, user: Reader) -> dict:
    rows = (await db.execute(select(SpeakerProposal).where(
        SpeakerProposal.proposer == user.user_id, SpeakerProposal.proposer_issuer == user.issuer,
        SpeakerProposal.hearing_id == hearing_id)
        .order_by(SpeakerProposal.created_at))).scalars()
    return {"proposals": [{
        "id": str(p.id), "segment_idxs": list(p.segment_idxs), "scope": p.scope, "name": p.name,
        "legislator_id": str(p.legislator_id) if p.legislator_id else None,
        "not_this_person": p.not_this_person, "status": PUBLIC_STATUS.get(p.status, p.status),
        "created_at": p.created_at.isoformat(),
    } for p in rows]}
