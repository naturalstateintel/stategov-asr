"""Deleting an account deletes that account's pending speaker proposals (D24).

Same shape as platform-api's account_purge (D22). Two routes in, one purge:

- `POST /internal/accounts/{clerk_user_id}/purge`, the fast path, for an app
  that hears Clerk's `user.deleted` first.
- A daily sweep in media-api-web that asks Clerk about every account with a
  live proposal and purges the ones Clerk no longer has. It catches a deletion
  nobody told us about.

A purge deletes the account's pending, paused, withdrawn and stale proposals,
and withdraws a rename card that no one else is still asking for. Verdicts
already made (accepted, rejected) stay as staff decisions: their proposer
becomes `deleted:<random>`, shown as "a deleted account", with no org and no
issuer, so nothing links them back to the person.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

import httpx
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import allowed_issuers
from .config import get_settings
from .models import ReviewCard, ReviewCardEvent, SpeakerProposal

logger = logging.getLogger(__name__)

DELETED_PREFIX = "deleted:"
PURGED_BY = "account-deleted"
SWEEP_INTERVAL_S = 24 * 3600
SWEEP_FIRST_DELAY_S = 600
# A sweep that finds more deleted accounts than this refuses to purge any.
# Mass 404s mean the key points at a different Clerk instance (dev vs prod),
# not that half the proposers left on the same day.
SWEEP_MAX_PURGES = 5
SWEEP_MAX_FRACTION = 0.2

_last_sweep: float | None = None


def _primary_issuer() -> str | None:
    issuers = allowed_issuers()
    return issuers[0] if issuers else None


def _of_account(clerk_user_id: str, issuer: str):
    """The account's rows. Rows from before issuers were recorded came in under
    the primary issuer."""
    iss = issuer.rstrip("/")
    same = SpeakerProposal.proposer_issuer == iss
    if iss == _primary_issuer():
        same = or_(same, SpeakerProposal.proposer_issuer.is_(None))
    return (SpeakerProposal.proposer == clerk_user_id, same)


async def purge_account(db: AsyncSession, clerk_user_id: str, issuer: str) -> dict[str, int]:
    """Remove one Clerk account's proposals, keeping staff verdicts anonymous."""
    who = _of_account(clerk_user_id, issuer)
    cards = set((await db.execute(select(SpeakerProposal.card_id).where(
        *who, SpeakerProposal.status == "pending", SpeakerProposal.card_id.is_not(None)))).scalars())
    deleted = (await db.execute(delete(SpeakerProposal).where(
        *who, SpeakerProposal.status.in_(("pending", "paused", "withdrawn", "stale"))))).rowcount or 0
    withdrawn = 0
    for card_id in sorted(cards):
        others = (await db.execute(select(func.count()).where(
            SpeakerProposal.card_id == card_id, SpeakerProposal.status == "pending"))).scalar_one()
        if others:
            continue
        hit = (await db.execute(update(ReviewCard).where(
            ReviewCard.id == card_id, ReviewCard.status == "pending").values(status="withdrawn"))).rowcount
        if hit:
            db.add(ReviewCardEvent(card_id=card_id, action="withdraw", acted_by=PURGED_BY))
            withdrawn += 1
    anonymized = (await db.execute(update(SpeakerProposal).where(*who).values(
        proposer=DELETED_PREFIX + uuid.uuid4().hex[:16], proposer_org=None, proposer_issuer=None))).rowcount or 0
    await db.flush()
    return {"deleted": deleted, "cards_withdrawn": withdrawn, "anonymized": anonymized}


async def _clerk_has_user(client: httpx.AsyncClient, clerk_user_id: str) -> bool | None:
    s = get_settings()
    r = await client.get(
        f"{s.clerk_api_url}/v1/users/{clerk_user_id}",
        headers={"Authorization": f"Bearer {s.clerk_secret_key}"},
    )
    if r.status_code == 200:
        return True
    if r.status_code == 404:
        return False
    return None


async def sweep_deleted_proposers(db: AsyncSession, *, force: bool = False) -> dict[str, int]:
    """Purge proposers Clerk no longer has. Throttled to once a day per process.
    Only the primary issuer's accounts: the secret key speaks for that one
    Clerk instance, and another instance's users would all read as deleted."""
    global _last_sweep
    s = get_settings()
    primary = _primary_issuer()
    if not s.clerk_secret_key or not primary:
        return {"skipped": 1}
    now = time.monotonic()
    if not force and _last_sweep is not None and now - _last_sweep < SWEEP_INTERVAL_S:
        return {"skipped": 1}
    _last_sweep = now

    ids = list((await db.execute(select(SpeakerProposal.proposer).where(
        ~SpeakerProposal.proposer.startswith(DELETED_PREFIX),
        or_(SpeakerProposal.proposer_issuer == primary, SpeakerProposal.proposer_issuer.is_(None)),
    ).distinct())).scalars())
    gone: list[str] = []
    async with httpx.AsyncClient(timeout=8.0) as client:
        for uid in ids:
            try:
                has = await _clerk_has_user(client, uid)
            except Exception:
                logger.exception("proposer sweep: clerk lookup failed; stopping")
                return {"checked": len(ids), "purged": 0}
            if has is None:
                logger.warning("proposer sweep: clerk gave no answer; stopping")
                return {"checked": len(ids), "purged": 0}
            if has is False:
                gone.append(uid)
    if len(gone) > SWEEP_MAX_PURGES or (ids and len(gone) > len(ids) * SWEEP_MAX_FRACTION):
        logger.error("proposer sweep: %d of %d proposers missing from Clerk; purging none "
                     "(wrong Clerk instance?)", len(gone), len(ids))
        return {"checked": len(ids), "purged": 0, "refused": len(gone)}
    for uid in gone:
        logger.info("proposer sweep: purging %s: %s", uid, await purge_account(db, uid, primary))
    return {"checked": len(ids), "purged": len(gone)}


async def run_sweeps() -> None:
    """Background loop for media-api-web: one sweep a day, never fatal."""
    from .db import session_scope

    await asyncio.sleep(SWEEP_FIRST_DELAY_S)
    while True:
        try:
            async with session_scope() as db:
                await sweep_deleted_proposers(db)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("proposer sweep failed")
        await asyncio.sleep(SWEEP_INTERVAL_S)
