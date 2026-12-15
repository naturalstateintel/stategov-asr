"""Self-hosted transcription fallback for `downloaded` hearings, run by hand.

Stopgap for when AssemblyAI refuses the account (billing, quota). An operator
machine runs the ASR and speaker turns over SSH, or in a local shell with
`--host local` when this runs on the ASR box itself (scripts/local_asr/
transcribe_turns.py: faster-whisper large-v3 plus ECAPA turn clustering), and
this module writes the result exactly the way the worker writes an AssemblyAI
transcript: segments, status `transcribing`, then the post-transcription passes.
The worker then matches speakers as usual.

AssemblyAI wins any race: the hearing is re-read under a row lock before the
write, and the local result is dropped if the worker has submitted or finished
it meanwhile. `--loop` stops by itself once the worker is submitting to
AssemblyAI again. Provenance lands in post_processing_flags["transcription"],
so these hearings can be found and re-transcribed later.

`--retranscribe --hearing <uuid>` replaces a finished local transcript with a
new run (e.g. after an ASR recipe fix). It refuses a hearing with any human
verdict (manual or mixed segments, speaker confirmations, resolved speaker or
entity reviews), voice enrollment clips, an AssemblyAI transcript, or one still
in flight. Every row that points at the old segments by idx, label or quote is
first saved to `--backup-dir`, then dropped: search vectors, pending reviews,
v2 turns, moments and the recap. Entity correction and chaptering run again on
the new text (chaptering needs its own key in the env). The hearing goes back
to `transcribing`, so the worker names speakers again, its AI content sweep
writes new moments and a recap, and the indexer re-embeds the segments.
`--restore <backup.json> --hearing <uuid>` undoes it: the saved segments,
chapters, moments and recap come back the same way.

Run (operator Mac, prod DB via the public URL, worker env for the passes):
  python -m legtrack_media.local_transcription [--hearing <uuid>] [--loop] [--dry-run]
On self-hosted ASR worker it runs as the stategov-transcribe user service with
`--loop --host local` (scripts/local_asr/stategov-transcribe.service).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shlex
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, func, select, text, update

from . import stages
from .db import session_scope
from .live_provisional import without_marker
from .models import Hearing, TranscriptSegment, VoiceEnrollmentClip
from .transcription import utterances_to_segments
from .worker import load_unsubmitted_hearings, run_post_transcription_passes

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
log = logging.getLogger("media.local_transcription")

DEFAULT_HOST = "asr-worker@localhost"  # self-hosted ASR worker
DEFAULT_BACKUP_DIR = "~/stategov-asr/backups"
LOCAL_HOST = "local"  # run on this machine, no SSH
REMOTE_DIR = "~/stategov-asr"


async def _ssh(host: str, cmd: str) -> bytes:
    if host == LOCAL_HOST:
        argv = ["bash", "-c", cmd]
    else:
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=60", host, cmd]
    proc = await asyncio.create_subprocess_exec(
        *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"{host} command failed ({proc.returncode}): {err.decode()[-400:]}")
    return out


async def remote_transcribe(host: str, hearing: Hearing) -> dict:
    """Run the ASR + turns on `host` (resumable: an existing output is reused)."""
    out = f"out/{hearing.id}.json"
    run = (f"cd {REMOTE_DIR} && (test -s {out} || .venv/bin/python transcribe_turns.py "
           f"{shlex.quote(hearing.audio_url)} {out} > logs/{hearing.id}.log 2>&1) && cat {out}")
    await _ssh(host, f"mkdir -p {REMOTE_DIR}/out {REMOTE_DIR}/logs")
    return json.loads(await _ssh(host, run))


async def assemblyai_back() -> bool:
    """True once the worker holds an AssemblyAI job again (submissions accepted)."""
    async with session_scope() as db:
        row = (await db.execute(
            select(Hearing.id).where(
                Hearing.ingest_status == "downloaded",
                Hearing.assemblyai_transcript_id.isnot(None),
            ).limit(1)
        )).first()
    return row is not None


HUMAN_METHODS = ("manual", "mixed")
# Passes re-run on a re-transcribed hearing: they read the transcript text.
# ai_content goes too, so the worker's sweep writes moments and a recap again.
RERUN_FLAGS = ("entities_corrected", "entity_stats", "chapters_populated", "chapter_count", "ai_content")
# Human answers about this hearing's segments, keyed by label or idx. Any one refuses.
HUMAN_REVIEW_SQL = (
    ("speaker_confirmations", "SELECT count(*) FROM speaker_confirmations WHERE hearing_id = :h"),
    ("speaker_reviews", "SELECT count(*) FROM speaker_review_queue WHERE hearing_id = :h AND status <> 'pending'"),
    # A resolver's verdict ('auto:...') is not a human one; it is redone on the new text.
    ("entity_reviews", "SELECT count(*) FROM entity_review_queue WHERE hearing_id = :h AND status <> 'pending' "
                       "AND COALESCE(resolved_by, '') NOT LIKE 'auto:%'"),
)
# Rows keyed to the segments by idx, label or quote: saved before a re-transcribe.
BACKUP_TABLES = ("transcript_segments", "transcript_turns", "hearing_chapters", "hearing_moments",
                 "hearing_recaps", "speaker_v2_turns", "speaker_review_queue", "entity_review_queue")
# Of those, the rows that go with the old segments (chapters are kept: they are
# timed by offset, and the chapter pass replaces them).
DERIVED_SQL = (
    "DELETE FROM segment_embeddings WHERE hearing_id = :h",
    "DELETE FROM entity_review_queue WHERE hearing_id = :h AND (status = 'pending' OR resolved_by LIKE 'auto:%')",
    "DELETE FROM speaker_review_queue WHERE hearing_id = :h AND status = 'pending'",
    "DELETE FROM speaker_v2_turns WHERE hearing_id = :h",
    "DELETE FROM hearing_moments WHERE hearing_id = :h",
    "DELETE FROM hearing_recaps WHERE hearing_id = :h",
)
# What --restore puts back verbatim (the worker redoes speakers and turns).
RESTORE_TABLES = ("hearing_chapters", "hearing_moments", "hearing_recaps")


async def retranscribe_refusal(db, hearing: Hearing) -> str | None:
    """Why this hearing must not be re-transcribed, or None."""
    if hearing.assemblyai_transcript_id is not None:
        return "assemblyai_transcript"
    if hearing.ingest_status in ("downloaded", "transcribing"):
        return f"in_flight ({hearing.ingest_status})"
    human = (await db.execute(select(func.count()).select_from(TranscriptSegment).where(
        TranscriptSegment.hearing_id == hearing.id, TranscriptSegment.source_method.in_(HUMAN_METHODS)))).scalar_one()
    if human:
        return f"human_labels ({human} segments)"
    clips = (await db.execute(select(func.count()).select_from(VoiceEnrollmentClip).where(
        VoiceEnrollmentClip.hearing_id == hearing.id))).scalar_one()
    if clips:
        return f"enrollment_clips ({clips})"
    for what, sql in HUMAN_REVIEW_SQL:
        n = (await db.execute(text(sql), {"h": hearing.id})).scalar_one()
        if n:
            return f"{what} ({n})"
    return None


async def backup_rows(db, hearing: Hearing, backup_dir: str) -> Path:
    """Save every row keyed to this hearing's segments, plus its flags, as JSON."""
    out: dict = {"hearing_id": str(hearing.id), "at": datetime.now(UTC).isoformat(),
                 "ingest_status": hearing.ingest_status, "post_processing_flags": hearing.post_processing_flags}
    for table in BACKUP_TABLES:
        rows = (await db.execute(text(f"SELECT to_jsonb(t)::text FROM {table} t WHERE hearing_id = :h"),
                                 {"h": hearing.id})).scalars().all()
        out[table] = [json.loads(r) for r in rows]
    path = Path(backup_dir).expanduser() / f"{hearing.id}-{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    log.info("  backup: %s (%d segments)", path, len(out["transcript_segments"]))
    return path


async def _insert_rows(db, table: str, rows: list[dict]) -> None:
    for row in rows:
        await db.execute(text(f"INSERT INTO {table} SELECT * FROM jsonb_populate_record(NULL::{table}, "
                              "CAST(:row AS jsonb))"), {"row": json.dumps(row)})


async def persist(hearing_id: uuid.UUID, result: dict, retranscribe: bool = False,
                  backup_dir: str = DEFAULT_BACKUP_DIR, provider: str = "local",
                  flags_extra: dict | None = None) -> str:
    segments = utterances_to_segments(result["utterances"])
    if not segments:
        return "no_segments"
    prov = {
        "provider": provider,
        **{k: result["meta"].get(k) for k in ("asr", "turns", "host", "speakers")},
        "at": datetime.now(UTC).isoformat(),
    }
    async with session_scope() as db:
        hearing = (await db.execute(
            select(Hearing).where(Hearing.id == hearing_id).with_for_update()
        )).scalar_one()
        if retranscribe:
            why = await retranscribe_refusal(db, hearing)
            if why:
                log.info("  %s not re-transcribed: %s", hearing_id, why)
                return f"refused: {why}"
            await backup_rows(db, hearing, backup_dir)
            for sql in DERIVED_SQL:
                await db.execute(text(sql), {"h": hearing.id})
            hearing.post_processing_flags = {k: v for k, v in (hearing.post_processing_flags or {}).items()
                                             if k not in RERUN_FLAGS}
        elif hearing.ingest_status == "failed":
            # A batch fallback failed while local/Modal ASR finished cleanly; recover it.
            log.info("  %s recovering from failed batch fallback with %s transcript", hearing_id, provider)
        elif hearing.ingest_status != "downloaded" or hearing.assemblyai_transcript_id is not None:
            log.info("  %s moved on (status=%s); dropping the local result", hearing_id, hearing.ingest_status)
            return "superseded_by_worker"
        await db.execute(delete(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing.id))
        await db.execute(
            TranscriptSegment.__table__.insert(),
            [{"hearing_id": hearing.id, **seg} for seg in segments],
        )
        # These segments replace any provisional live-capture ones (live_provisional.py).
        cleaned_flags = without_marker(hearing.post_processing_flags)
        if hearing.ingest_status == "failed" and isinstance(cleaned_flags, dict):
            cleaned_flags = {k: v for k, v in cleaned_flags.items() if k != "assemblyai_job"}
        hearing.post_processing_flags = cleaned_flags
        values: dict = {"ingest_status": "transcribing", "post_processing_flags": hearing.post_processing_flags}
        if hearing.ingest_status == "failed":
            values["assemblyai_transcript_id"] = None
            values["ingest_error"] = None
        if result.get("duration"):
            values["duration_ms"] = int(result["duration"] * 1000)
        await db.execute(update(Hearing).where(Hearing.id == hearing.id).values(**values))
        flags = dict(hearing.post_processing_flags or {})
        try:
            flags = await run_post_transcription_passes(hearing, db)
        except Exception:  # same guard as the worker
            log.exception("  post-transcription passes failed for %s", hearing.id)
        flags["transcription"] = prov
        flags.update(flags_extra or {})
        await db.execute(update(Hearing).where(Hearing.id == hearing.id).values(post_processing_flags=flags))
        await stages.record(db, hearing.id, "transcript_ready", detail={"source": provider})
    log.info("  wrote %d segments (%s speakers) -> transcribing", len(segments), prov["speakers"])
    return "transcribed"


async def restore(hearing_id: uuid.UUID, backup: dict, backup_dir: str = DEFAULT_BACKUP_DIR) -> str:
    """Put a --retranscribe backup back: segments, chapters, moments, recap and flags."""
    if backup.get("hearing_id") != str(hearing_id):
        return "refused: backup is for another hearing"
    async with session_scope() as db:
        hearing = (await db.execute(
            select(Hearing).where(Hearing.id == hearing_id).with_for_update()
        )).scalar_one()
        why = await retranscribe_refusal(db, hearing)
        if why:
            return f"refused: {why}"
        await backup_rows(db, hearing, backup_dir)
        for sql in DERIVED_SQL:
            await db.execute(text(sql), {"h": hearing.id})
        await db.execute(text("DELETE FROM hearing_chapters WHERE hearing_id = :h"), {"h": hearing.id})
        await db.execute(delete(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing.id))
        # turn_id points at turns the worker rebuilds; they are not restored.
        await _insert_rows(db, "transcript_segments",
                           [{k: v for k, v in r.items() if k != "turn_id"} for r in backup["transcript_segments"]])
        for table in RESTORE_TABLES:
            await _insert_rows(db, table, backup.get(table) or [])
        await db.execute(update(Hearing).where(Hearing.id == hearing.id).values(
            ingest_status="transcribing", post_processing_flags=backup["post_processing_flags"]))
    log.info("  restored %d segments -> transcribing", len(backup["transcript_segments"]))
    return "restored"


async def one(host: str, hearing: Hearing, dry_run: bool, retranscribe: bool = False,
              backup_dir: str = DEFAULT_BACKUP_DIR) -> str:
    log.info("→ local transcribe %s %s %s", hearing.id, hearing.date, hearing.title)
    if not hearing.audio_url:
        return "no_audio"
    result = await remote_transcribe(host, hearing)
    log.info("  remote: %d utterances, %.2f h, %s", len(result["utterances"]),
             (result.get("duration") or 0) / 3600, result["meta"].get("seconds"))
    if dry_run:
        print(json.dumps({"hearing": str(hearing.id), "segments": len(utterances_to_segments(result["utterances"])),
                          **result["meta"]}))
        return "dry_run"
    return await persist(hearing.id, result, retranscribe, backup_dir)


async def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hearing", help="one media hearings.id; default: the downloaded queue, oldest first")
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"SSH target that runs transcribe_turns.py, or '{LOCAL_HOST}' for this machine")
    ap.add_argument("--loop", action="store_true", help="keep draining the queue until AssemblyAI is back")
    ap.add_argument("--interval", type=int, default=900, help="seconds between queue checks with --loop")
    ap.add_argument("--dry-run", action="store_true", help="transcribe and print; write nothing")
    ap.add_argument("--retranscribe", action="store_true",
                    help="with --hearing: replace a finished local transcript (refuses human-labelled hearings)")
    ap.add_argument("--backup-dir", default=DEFAULT_BACKUP_DIR,
                    help="where --retranscribe and --restore save the rows they replace")
    ap.add_argument("--restore", metavar="BACKUP_JSON",
                    help="with --hearing: put a --retranscribe backup back")
    a = ap.parse_args()
    if (a.retranscribe or a.restore) and not a.hearing:
        ap.error("--retranscribe and --restore need --hearing")
    if a.restore:
        backup = json.loads(Path(a.restore).expanduser().read_text())
        log.info("  outcome: %s", await restore(uuid.UUID(a.hearing), backup, a.backup_dir))
        return
    while True:
        if a.loop and await assemblyai_back():
            log.info("worker holds an AssemblyAI job again; stopping the local fallback")
            return
        async with session_scope() as db:
            if a.hearing:
                h = await db.get(Hearing, uuid.UUID(a.hearing))
                queue = [h] if h is not None else []
            else:
                queue = await load_unsubmitted_hearings(db, 50)
        log.info("queue: %d hearing(s) waiting", len(queue))
        for h in queue:
            if not a.hearing and a.loop and await assemblyai_back():
                break
            try:
                log.info("  outcome: %s", await one(a.host, h, a.dry_run, a.retranscribe, a.backup_dir))
            except Exception:  # one bad hearing must not stop the queue
                log.exception("  local transcription failed for %s; left as downloaded", h.id)
        if not a.loop or a.hearing:
            return
        await asyncio.sleep(a.interval)


if __name__ == "__main__":
    asyncio.run(_main())
