"""Find hearings whose speaker naming a worker restart cut off.

The worker names a hearing (speaker_v2) right after it marks it matched, so a
redeploy in between leaves a matched hearing whose current transcript was never
named. The worker's resume sweep (worker._speaker_v2_resume_pass) finds them
here and runs the same pass again. That is safe to repeat: a v2 run first
reverts the hearing's own v2 names, and it never names or learns from human
verdicts (manual / mixed segments).

A hearing is unfinished when it is matched, its transcript was written on or
after `since`, and its last completed v2 run in the current mode
(post_processing_flags["speaker_v2"]) is missing or older than the transcript.
"Written" is the oldest segment's created_at, so a re-transcription counts and
an admin split (one new row) does not. Each transcript gets at most MAX_TRIES
attempts (post_processing_flags["speaker_v2_resume"]), so a hearing v2 cannot
finish is not retried forever.

A try records the Railway deployment it ran under. When the last try started
under an older deployment, a redeploy cut it off rather than the hearing (a
crash restarts the same deployment), so that try is given back. Every start
still counts toward MAX_ATTEMPTS, which bounds a hearing that only ever ends in
redeploys.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, date, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

RESUME_KEY = "speaker_v2_resume"
MAX_TRIES = 2
MAX_ATTEMPTS = 6

_UNFINISHED = text("""
    WITH s AS (
        SELECT t.hearing_id, min(t.created_at) AS written
        FROM transcript_segments t JOIN hearings h ON h.id = t.hearing_id
        WHERE h.ingest_status = 'matched'
        GROUP BY t.hearing_id
    )
    SELECT h.id, s.written, h.post_processing_flags -> :rk AS resume
    FROM hearings h JOIN s ON s.hearing_id = h.id
    WHERE s.written >= :since
      AND (h.post_processing_flags -> 'speaker_v2' IS NULL
           OR h.post_processing_flags -> 'speaker_v2' ->> 'mode' IS DISTINCT FROM :mode
           OR (h.post_processing_flags -> 'speaker_v2' ->> 'run_at')::timestamptz < s.written)
    ORDER BY s.written DESC
""")


async def find_unfinished(db: AsyncSession, mode: str, since: date) -> list[tuple[uuid.UUID, datetime, int]]:
    """(hearing id, transcript written at, tries so far) for every unfinished
    hearing, newest transcript first, including ones out of tries (tries >= MAX_TRIES)."""
    rows = (await db.execute(_UNFINISHED, {
        "rk": RESUME_KEY, "mode": mode,
        "since": datetime(since.year, since.month, since.day, tzinfo=UTC),
    })).all()
    out = []
    for hid, written, resume in rows:
        r = _load(resume)
        same = r.get("written") == written.isoformat()
        tries = int(r.get("tries", 0)) if same else 0
        if same and tries and r.get("deploy") and r["deploy"] != _deploy_id():
            tries -= 1  # a redeploy cut the last try off, not the hearing
        if same and int(r.get("attempts", 0)) >= MAX_ATTEMPTS:
            tries = max(tries, MAX_TRIES)
        out.append((hid, written, tries))
    return out


def _load(v) -> dict:
    return v if isinstance(v, dict) else json.loads(v) if v else {}


def _deploy_id() -> str:
    return os.environ.get("RAILWAY_DEPLOYMENT_ID", "")


async def record_try(db: AsyncSession, hearing_id: uuid.UUID, written: datetime, tries: int) -> None:
    """Count an attempt before it runs, so a crash mid-run still uses one up."""
    prev = _load((await db.execute(text(
        "SELECT post_processing_flags -> :rk FROM hearings WHERE id = :id"
    ), {"rk": RESUME_KEY, "id": hearing_id})).scalar())
    attempts = int(prev.get("attempts", 0)) + 1 if prev.get("written") == written.isoformat() else 1
    await db.execute(text(
        "UPDATE hearings SET post_processing_flags = "
        "COALESCE(post_processing_flags, '{}'::jsonb) || CAST(:flags AS jsonb) WHERE id = :id"
    ), {"id": hearing_id, "flags": json.dumps({RESUME_KEY: {
        "written": written.isoformat(), "tries": tries, "attempts": attempts, "deploy": _deploy_id(),
        "at": datetime.now(UTC).isoformat()}})})
