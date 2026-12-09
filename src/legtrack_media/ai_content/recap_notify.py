"""Tell platform-api the moment a cited recap is stored (W106N).

platform-api delivers the recap to the people who covered the hearing
(POST /api/internal/media/recap-ready, header `x-stategov-service-token`).
This module only hands it the recap; who gets it, and whether any mail is
sent, is decided there.

Off until PLATFORM_SERVICE_TOKEN is set. Sent for a recent hearing only
(RECAP_NOTIFY_MAX_AGE_DAYS): a backfilled recap of an old hearing is not news,
and its bill numbers belong to another session. Fails open: an error here is
logged and the sweep carries on, the recap is stored either way.
"""
from __future__ import annotations

import logging
import re
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..config import get_settings

log = logging.getLogger("media.ai_content.recap_notify")

PATH = "/api/internal/media/recap-ready"
MIN_TOKEN_CHARS = 32
TIMEOUT_SECONDS = 20.0
MAX_SENTENCES = 60
MAX_BILLS = 60
_MEASURE = re.compile(r"^[A-Z]{1,4}\d{1,6}$")


def clean_bills(bills: list[Any]) -> list[str]:
    """Distinct measure numbers ('SB10'), in the order given."""
    out: list[str] = []
    for bill in bills:
        measure = re.sub(r"\s+", "", bill).upper() if isinstance(bill, str) else ""
        if _MEASURE.match(measure) and measure not in out:
            out.append(measure)
    return out[:MAX_BILLS]


def is_safe_endpoint(url: str) -> bool:
    """The service token only ever goes over HTTPS or to loopback."""
    parsed = urlsplit((url or "").strip())
    return (parsed.scheme == "https" and bool(parsed.hostname)) or (
        parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    )


def is_fresh(on: date | None, today: date | None = None) -> bool:
    if on is None:
        return False
    today = today or datetime.now(UTC).date()
    return today - timedelta(days=get_settings().recap_notify_max_age_days) <= on <= today + timedelta(days=1)


def build_payload(hearing: Any, sentences: list[dict], bills: list[Any]) -> dict:
    """The recap-ready body for one hearing: its ids, the cited sentences and
    the measures its chapters and moments name."""
    keys = [
        str(k)
        for k in (hearing.sliq_content_id, hearing.platform_scheduled_meeting_id, hearing.arkleg_hearing_id)
        if k
    ]
    return {
        "hearing_id": str(hearing.id),
        "hearing_keys": keys[:8],
        "committee_name": (hearing.title or "")[:300],
        "meeting_date": hearing.date.isoformat() if hearing.date else None,
        "sentences": [
            {
                "text": str(s.get("text") or "")[:4000],
                "citations": [
                    {"start_ms": int(c["start_ms"])}
                    for c in (s.get("citations") or [])[:50]
                    if isinstance(c, dict) and isinstance(c.get("start_ms"), (int, float)) and c["start_ms"] >= 0
                ],
            }
            for s in sentences[:MAX_SENTENCES]
            if isinstance(s, dict)
        ],
        "bills_discussed": clean_bills(bills),
    }


async def _post(url: str, payload: dict, token: str) -> int:
    """One POST to platform-api; its status code. Tests replace it."""
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
        r = await client.post(url, json=payload, headers={"X-StateGov-Service-Token": token})
    return r.status_code


async def notify_recap_ready(hearing: Any, sentences: list[dict], bills: list[Any]) -> bool:
    """POST the stored recap to platform-api. True when it answered 2xx.
    Never raises."""
    try:
        s = get_settings()
        token = (s.platform_service_token or "").strip()
        if len(token) < MIN_TOKEN_CHARS:
            return False
        if not is_fresh(hearing.date):
            log.info("recap notify: %s skipped, not a recent hearing", hearing.id)
            return False
        target = s.platform_api_base.rstrip("/") + PATH
        if not is_safe_endpoint(target):
            log.warning("recap notify: refused non-TLS non-loopback endpoint for %s", hearing.id)
            return False
        status = await _post(target, build_payload(hearing, sentences, bills), token)
        if status >= 300:
            log.warning("recap notify: platform answered %d for %s", status, hearing.id)
            return False
        log.info("recap notify: %s delivered", hearing.id)
        return True
    except Exception as exc:
        # The exception text can carry the request's headers; log its type only.
        log.warning("recap notify: failed for %s: %s", getattr(hearing, "id", "?"), type(exc).__name__)
        return False
