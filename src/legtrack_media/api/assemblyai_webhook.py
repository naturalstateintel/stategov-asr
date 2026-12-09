"""AssemblyAI completion webhook (W106B spec section 4.3 step 1).

    POST /internal/assemblyai/webhook   {"transcript_id": "...", "status": "completed"}

A job submitted with ASSEMBLYAI_WEBHOOK_URL and ASSEMBLYAI_WEBHOOK_SECRET set
makes AssemblyAI call this route when it finishes. The call proves itself
with the secret in the `X-StateGov-Webhook-Secret` header (a constant-time
compare), never with the internal service token, which AssemblyAI does not
hold.

The route does no transcript work itself. It stamps the hearing's job flag
(`post_processing_flags.assemblyai_job.webhook_at`), and the worker, which
checks for that stamp every few seconds while idle, polls the job at once
(worker._wait_for_next_cycle). Idempotent: a repeat, a job for a hearing
that has moved on, or an unknown job answers 200 and changes nothing, so
AssemblyAI never retries forever. The worker's 60 s poll stays the fallback
if a webhook is lost.
"""

from __future__ import annotations

import hmac
import logging
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_session
from ..transcription import WEBHOOK_HEADER

log = logging.getLogger("legtrack_media.assemblyai_webhook")

router = APIRouter()
DbSession = Annotated[AsyncSession, Depends(get_session)]


class WebhookIn(BaseModel):
    transcript_id: str = Field(..., min_length=1, max_length=128)
    status: str | None = Field(default=None, max_length=32)


def _verify(request: Request) -> None:
    expected = get_settings().assemblyai_webhook_secret
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Webhook secret not configured on the server",
        )
    got = request.headers.get(WEBHOOK_HEADER, "")
    if not hmac.compare_digest(got.encode(), expected.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)


@router.post("/assemblyai/webhook")
async def assemblyai_webhook(body: WebhookIn, request: Request, db: DbSession) -> dict:
    _verify(request)
    now = datetime.now(UTC).isoformat()
    row = (
        await db.execute(
            text(
                """
                UPDATE hearings
                SET post_processing_flags = jsonb_set(
                    COALESCE(post_processing_flags, '{}'::jsonb),
                    '{assemblyai_job}',
                    COALESCE(post_processing_flags->'assemblyai_job', '{}'::jsonb)
                      || jsonb_build_object('webhook_at', CAST(:now AS text),
                                            'webhook_status', CAST(:status AS text))
                )
                WHERE assemblyai_transcript_id = :tid AND ingest_status = 'downloaded'
                RETURNING id
                """
            ),
            {"tid": body.transcript_id, "now": now, "status": (body.status or "")[:32]},
        )
    ).first()
    await db.commit()
    if row is None:
        log.info("assemblyai webhook: no waiting hearing for job %s", body.transcript_id)
        return {"ok": True, "queued": False}
    log.info("assemblyai webhook: job %s (%s) for hearing %s", body.transcript_id, body.status, row[0])
    return {"ok": True, "queued": True}
