"""Run speaker-ID v2 on one hearing, by hand.

Shadow by default, regardless of SPEAKER_V2_MODE: an explicit human run. Writes
only speaker_v2_turns, voice_library_v2 and post_processing_flags["speaker_v2"];
--dry-run writes nothing and prints the telemetry.

--mode live also writes auto-tier names onto still-unknown segments, as the
worker does in live mode (live.py; revert with `live --revert`). It refuses a
hearing the worker may be on: ingest not finished, or touched in the last hour.
--replace-v1 (live only) lets those auto-tier names also replace v1 voice_match /
evidence names, keeping what they replaced so `live --revert` restores it.

--eval-out PATH is an accuracy check against human labels: it implies
--dry-run, treats human-labelled segments as open (their names are hidden from
v2, which normally skips them), and writes every named turn with its times to
PATH as CSV, to be scored against those labels.

--capture PATH also pickles every input the naming step saw (segments, roster,
witnesses, known external names, the raw library rows and twin group, turn
voices and the reader's raw replies), so `replay.py` can rerun naming offline in
seconds with no audio, DB or LLM. The file holds voice vectors: keep it on our
own machines.

Run:  python -m legtrack_media.speakers.v2.backfill --hearing <uuid> [--mode live [--replace-v1]] [--dry-run] [--eval-out PATH] [--capture PATH]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import logging
import pickle
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from ...db import session_scope
from ...models import Hearing
from .library import LibraryStore
from .reader import _complete
from .run import load_inputs, run_speaker_v2
from .turn_embed import embed_turns

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
log = logging.getLogger("media.speaker_v2.backfill")


DONE_STATUSES = ("matched", "reviewed")
QUIET = timedelta(hours=1)


def worker_busy(hearing, now: datetime) -> str | None:
    """Why a live run must leave this hearing to the worker, or None."""
    if hearing.ingest_status not in DONE_STATUSES:
        return f"ingest_status={hearing.ingest_status}"
    at = hearing.ingest_status_at
    if at is not None and now - at < QUIET:
        return "ingest status changed in the last hour"
    ran = ((hearing.post_processing_flags or {}).get("speaker_v2") or {}).get("run_at")
    if ran and now - datetime.fromisoformat(ran) < QUIET:
        return "speaker_v2 ran in the last hour"
    return None


async def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hearing", required=True, help="media hearings.id (uuid)")
    ap.add_argument("--dry-run", action="store_true", help="compute and print; write nothing")
    ap.add_argument("--eval-out", help="dry run with human labels hidden; named turns to this CSV")
    ap.add_argument("--capture", help="pickle the naming inputs here, for replay.py")
    ap.add_argument("--mode", choices=("shadow", "live"), default="shadow",
                    help="live also names still-unknown segments at the auto tier")
    ap.add_argument("--replace-v1", action="store_true",
                    help="with --mode live, auto-tier names also replace v1 voice_match / evidence names "
                         "(the revert restores them)")
    args = ap.parse_args()
    hid = uuid.UUID(args.hearing)
    live = args.mode == "live" and not (args.dry_run or args.eval_out or args.capture)
    async with session_scope() as db:
        hearing = await db.get(Hearing, hid)
        if hearing is None:
            raise SystemExit(f"no hearing {hid}")
        if not hearing.audio_url:
            raise SystemExit(f"hearing {hid} has no audio_url")
        if live:
            busy = worker_busy(hearing, datetime.now(UTC))
            if busy:
                raise SystemExit(f"hearing {hid} skipped: {busy}")
        segments, roster, witnesses = await load_inputs(hearing, db)
    if not segments:
        raise SystemExit(f"hearing {hid} has no transcript segments")
    turns: list = []
    orig = segments
    if args.eval_out:
        segments = [SimpleNamespace(idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
                                    diarization_label=s.diarization_label, source_method=None)
                    for s in segments]
    kw: dict = {}
    cap: dict = {}
    if args.capture:
        from sqlalchemy import select

        from ...models import ExternalSpeaker

        async with session_scope() as db:
            store = LibraryStore(db)
            per, names = await store.load()
            twins = await store.twins(hid)
            known = [n for n in (await db.execute(select(ExternalSpeaker.display_name))).scalars() if n and n.strip()]
            ext_ids = sorted({s.external_speaker_id for s in orig if getattr(s, "external_speaker_id", None)})
            ext_names = {str(i): n for i, n in (await db.execute(
                select(ExternalSpeaker.id, ExternalSpeaker.display_name).where(ExternalSpeaker.id.in_(ext_ids))
            )).all()} if ext_ids else {}
        replies: dict[str, tuple | None] = {}

        def embed(*a, **k):
            out = embed_turns(*a, **k)
            cap["embed"] = out
            return out

        async def complete(prompt: str):
            key = hashlib.sha256(prompt.encode()).hexdigest()
            try:
                replies[key] = await _complete(prompt)
            except Exception:
                replies[key] = None
                raise
            return replies[key]

        kw = {"embed": embed, "complete": complete, "known": known}
        cap.update(hearing={k: getattr(hearing, k, None) for k in ("id", "title", "date", "jurisdiction")},
                   segments=[{"idx": s.idx, "start_ms": s.start_ms, "end_ms": s.end_ms, "text": s.text,
                              "diarization_label": s.diarization_label,
                              "source_method": s.source_method,
                              "legislator_id": str(s.legislator_id) if s.legislator_id else None,
                              "external_speaker_id": str(s.external_speaker_id) if s.external_speaker_id else None}
                             for s in orig],
                   ext_names=ext_names,
                   roster=roster, witnesses=witnesses, known=known, per=per, names=names,
                   single=sorted(store.single),
                   twins=sorted(twins), replies=replies)
    async with session_scope() as db:
        stats = await run_speaker_v2(hearing, db, segments, roster, witnesses, "live" if live else "shadow",
                                     dry_run=args.dry_run or bool(args.eval_out) or bool(args.capture),
                                     turns_out=turns, replace_v1=args.replace_v1, **kw)
    if args.capture:
        cap["stats"] = stats
        with open(args.capture, "wb") as f:
            pickle.dump(cap, f)
    if args.eval_out:
        times = {int(s.idx): (int(s.start_ms), int(s.end_ms)) for s in segments}
        with open(args.eval_out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["hearing_id", "start_ms", "end_ms", "display_name", "method"])
            for r in turns:
                a, b = times[r["segment_idx"]]
                w.writerow([hid, a, b, r["display_name"], r["method"]])
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    asyncio.run(_main())
