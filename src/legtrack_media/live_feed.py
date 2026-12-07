"""Reads from the live service's public feed (modules/live), for the live record.

The live service transcribes a hearing while it airs. When the archive recording lands, the
ready endpoint asks the feed whether live heard enough of it; if so the hearing is flagged
`post_processing_flags["live"] = {"status": "pending"}`, the worker leaves it out of the
AssemblyAI batch queue for `live_handoff_wait_minutes`, and live_handoff.py builds the record
from the live words instead. Every failure here means "no live record": batch as before.

Before the archive lands, live_provisional.py reads the feed's hearing list and transcripts to
publish a provisional record as soon as SLIQ reports a hearing ended.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime

import httpx

from .config import get_settings

log = logging.getLogger("legtrack_media.live_feed")


async def coverage(content_id: str | None) -> dict | None:
    """The feed's coverage for one SLIQ content id, or None (feed off, unreachable, or no id)."""
    base = get_settings().live_feed_url
    if not base or not content_id:
        return None
    try:
        async with httpx.AsyncClient(base_url=base, timeout=5) as client:
            r = await client.get("/api/coverage", params={"hearing_id": content_id})
            r.raise_for_status()
            return r.json()
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("live feed coverage for %s unavailable: %s", content_id, exc)
        return None


async def _get(path: str, **params) -> dict | None:
    base = get_settings().live_feed_url
    if not base:
        return None
    try:
        async with httpx.AsyncClient(base_url=base, timeout=15) as client:
            r = await client.get(path, params=params)
            r.raise_for_status()
            return r.json()
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("live feed %s unavailable: %s", path, exc)
        return None


async def hearings() -> list[dict] | None:
    """Every hearing the feed knows, with its SLIQ status, or None when the feed is unreachable."""
    state = await _get("/api/state")
    return None if state is None else list(state.get("hearings") or [])


async def transcript(content_id: str) -> dict | None:
    """The feed's final turns for one SLIQ content id, with word times where captured."""
    return await _get("/api/transcript", hearing_id=content_id)


async def pending_flag(content_id: str | None) -> dict | None:
    """The `live` flag for a hearing the live service heard enough of, else None."""
    cov = await coverage(content_id)
    if not cov or (cov.get("final_segments") or 0) < get_settings().live_min_final_segments:
        return None
    return {"status": "pending", "since": datetime.now(UTC).isoformat(),
            "final_segments": cov["final_segments"], "connections": cov.get("connections")}
