#!/usr/bin/env python3
"""Backfill embeddings for legacy speaker_review_queue rows.

Before migration 0005 the worker discarded the ECAPA embeddings it
computed for unmatched diarization labels. The ~604 pending rows in
production therefore have `embeddings IS NULL`, which forces the admin
confirm path into a slow per-clip re-extract.

This script walks those rows and runs ECAPA against
`clip_url[clip_start_ms..clip_end_ms]` once per row, persisting the
result inline. After it finishes, every confirm becomes a sub-second
DB write.

Single-process / single-threaded by design — ECAPA on CPU is the
bottleneck and parallelism inside one container hurts more than it
helps. Resumable: only touches rows where embeddings IS NULL.

Env:
  DATABASE_URL  — async media Postgres URL (asyncpg)

Usage:
  uv run python -m scripts.backfill_review_queue_embeddings --dry-run
  uv run python -m scripts.backfill_review_queue_embeddings
  uv run python -m scripts.backfill_review_queue_embeddings --limit 50
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

# Allow running as a script from the module root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from legtrack_media.models import SpeakerReviewQueue, TranscriptSegment  # noqa: E402
from legtrack_media.speakers.embeddings import (  # noqa: E402
    extract_speaker_embeddings_from_url,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("backfill")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process at most N rows; useful for smoke testing.",
    )
    parser.add_argument(
        "--only-pending", action="store_true", default=True,
        help="Restrict to status='pending' (default). Set --include-resolved "
             "to also fill embeddings on already-resolved rows.",
    )
    parser.add_argument(
        "--include-resolved", action="store_true",
        help="Also process resolved/skipped rows.",
    )
    args = parser.parse_args()

    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        log.error("DATABASE_URL not set")
        return 2
    if "+asyncpg" not in db_url:
        # Match the runtime convention.
        db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)

    engine = create_async_engine(db_url, pool_pre_ping=True, future=True)
    Session = async_sessionmaker(engine, expire_on_commit=False)

    statuses = ["pending"] if not args.include_resolved else None

    async with Session() as session:
        stmt = (
            select(SpeakerReviewQueue)
            .where(SpeakerReviewQueue.embeddings.is_(None))
            .where(SpeakerReviewQueue.clip_url.is_not(None))
            .order_by(SpeakerReviewQueue.id.asc())
        )
        if statuses is not None:
            stmt = stmt.where(SpeakerReviewQueue.status.in_(statuses))
        if args.limit is not None:
            stmt = stmt.limit(args.limit)
        rows = list((await session.execute(stmt)).scalars().all())

    log.info("Found %d rows needing embeddings backfill", len(rows))
    if args.dry_run:
        for r in rows[:10]:
            log.info(
                "  would process item=%d hearing=%s label=%s [%dms-%dms]",
                r.id, r.hearing_id, r.diarization_label,
                r.clip_start_ms or 0, r.clip_end_ms or 0,
            )
        if len(rows) > 10:
            log.info("  ... and %d more", len(rows) - 10)
        return 0

    # Group by clip_url so each hearing's audio file downloads once. The
    # underlying _download_audio caches by basename, but processing all of
    # one hearing's rows back-to-back keeps the waveform tensor warm too.
    by_url: dict[str, list[SpeakerReviewQueue]] = {}
    for r in rows:
        if r.clip_url:
            by_url.setdefault(r.clip_url, []).append(r)

    total_ok = 0
    total_skip = 0
    for url, group in by_url.items():
        log.info("Hearing audio: %s (%d rows)", url, len(group))

        # The queue row stores only the outer (clip_start_ms, clip_end_ms)
        # bounding range — the underlying utterance offsets that the worker
        # actually fed to ECAPA are gone. Recover them by joining back to
        # transcript_segments on (hearing_id, diarization_label). That gives
        # us the same N-utterances-per-label shape the worker had, so we
        # clear MIN_EMBEDDINGS_PER_SPEAKER=2 naturally.
        seg_dicts: list[dict] = []
        item_label_map: dict[int, str] = {}  # item_id -> synthetic label
        async with Session() as session:
            for r in group:
                synthetic_label = f"item_{r.id}"
                item_label_map[r.id] = synthetic_label
                utt_rows = (
                    await session.execute(
                        select(TranscriptSegment.start_ms, TranscriptSegment.end_ms)
                        .where(TranscriptSegment.hearing_id == r.hearing_id)
                        .where(
                            TranscriptSegment.diarization_label == r.diarization_label
                        )
                        .order_by(TranscriptSegment.idx.asc())
                    )
                ).all()
                if utt_rows:
                    seg_dicts.extend(
                        {
                            "speaker": synthetic_label,
                            "start_ms": int(start),
                            "end_ms": int(end),
                        }
                        for start, end in utt_rows
                    )
                elif r.clip_start_ms is not None and r.clip_end_ms is not None:
                    # Fall back to splitting the outer range into halves
                    # so we still produce 2 embeddings.
                    mid = (int(r.clip_start_ms) + int(r.clip_end_ms)) // 2
                    seg_dicts.append({
                        "speaker": synthetic_label,
                        "start_ms": int(r.clip_start_ms),
                        "end_ms": max(mid, int(r.clip_start_ms) + 1500),
                    })
                    seg_dicts.append({
                        "speaker": synthetic_label,
                        "start_ms": min(mid, int(r.clip_end_ms) - 1500),
                        "end_ms": int(r.clip_end_ms),
                    })

        if not seg_dicts:
            log.warning("  no usable utterances; skipping group")
            total_skip += len(group)
            continue

        try:
            by_label = await asyncio.to_thread(
                extract_speaker_embeddings_from_url, url, seg_dicts
            )
        except Exception:  # noqa: BLE001
            log.exception("  extraction failed; skipping group")
            total_skip += len(group)
            continue

        async with Session() as session:
            for r in group:
                embs = by_label.get(item_label_map[r.id], [])
                if not embs:
                    total_skip += 1
                    continue
                await session.execute(
                    update(SpeakerReviewQueue)
                    .where(SpeakerReviewQueue.id == r.id)
                    .values(embeddings=embs)
                )
                total_ok += 1
            await session.commit()
        log.info("  ok=%d skip=%d (running)", total_ok, total_skip)

    log.info("Backfill done. ok=%d skip=%d", total_ok, total_skip)
    await engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
