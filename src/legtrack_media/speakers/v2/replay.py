"""Rerun speaker-ID v2 naming offline from `backfill --capture` files.

A capture holds everything the naming step saw for one hearing: segments,
roster, witnesses, known external names, the raw library rows and the hearing's
twin group, turn voices and the reader's raw replies. Replay feeds those back
through `run_speaker_v2` (dry run, no DB, no audio, no LLM), so a change to
fusion, chair, signals or reader verification can be scored on every captured
hearing in seconds. A reader prompt that changed since the capture has no
cached reply and counts as a failed chunk.

Human labels stay hidden (as with --eval-out) unless --respect-locks.

Run:  python -m legtrack_media.speakers.v2.replay CAPTURE.pkl [...] --out named.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import pickle
import uuid
from pathlib import Path
from types import SimpleNamespace

from .library import entries_from
from .run import run_speaker_v2
from .tiers import tier


def load(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def segments_of(cap: dict, respect_locks: bool = False) -> list[SimpleNamespace]:
    return [SimpleNamespace(idx=s["idx"], start_ms=s["start_ms"], end_ms=s["end_ms"], text=s["text"],
                            diarization_label=s["diarization_label"],
                            source_method=s.get("source_method") if respect_locks else None)
            for s in cap["segments"]]


def library_of(cap: dict, extra: dict | None = None, single: set | None = None) -> tuple[dict, dict]:
    """(entries, names) as the live run would have read them, leaving out the
    hearing's twin group. `extra` = more {identity: {hearing: centroid}} rows,
    `single` = more (identity, hearing) rows built from one anchor turn."""
    per = {k: dict(v) for k, v in cap["per"].items()}
    for k, hs in (extra or {}).items():
        per.setdefault(k, {}).update(hs)
    one = {tuple(x) for x in cap.get("single", ())} | set(single or ())
    return entries_from(per, set(cap["twins"]), single=one), cap["names"]


async def replay_one(cap: dict, *, respect_locks: bool = False, library: tuple[dict, dict] | None = None,
                     params=None, roster: list[dict] | None = None, loose: bool = False) -> tuple[dict, list[dict]]:
    """Naming for one capture. `roster` replaces the captured roster (with
    loose=True so the reader replies still line up)."""
    replies = cap["replies"]
    in_order = list(replies.values())
    calls = [0]

    async def complete(prompt: str):
        # Exact prompt first; with loose=True a changed prompt (e.g. a new roster
        # header over the same transcript lines) takes the reply at the same call
        # position, since chunking depends only on the transcript.
        k = calls[0]
        calls[0] += 1
        got = replies.get(hashlib.sha256(prompt.encode()).hexdigest())
        if got is None and loose and k < len(in_order):
            got = in_order[k]
        if got is None:
            raise KeyError("no cached reply")
        return got

    def embed(*_a, **_k):
        return cap["embed"]

    h = cap["hearing"]
    hearing = SimpleNamespace(id=uuid.UUID(str(h["id"])), title=h.get("title"), date=h.get("date"),
                              jurisdiction=h.get("jurisdiction"), audio_url="replay://")
    turns: list[dict] = []
    stats = await run_speaker_v2(hearing, None, segments_of(cap, respect_locks), roster or cap["roster"],
                                 cap["witnesses"],
                                 "shadow", embed=embed, complete=complete, dry_run=True, params=params,
                                 turns_out=turns, known=cap["known"], library=library or library_of(cap))
    return stats, turns


def write_named(path: str | Path, rows: list[tuple[dict, list[dict]]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hearing_id", "start_ms", "end_ms", "display_name", "method", "tier"])
        for cap, turns in rows:
            times = {int(s["idx"]): (int(s["start_ms"]), int(s["end_ms"])) for s in cap["segments"]}
            for r in turns:
                a, b = times[r["segment_idx"]]
                w.writerow([cap["hearing"]["id"], a, b, r["display_name"], r["method"], r.get("tier") or tier(r["method"], r["score"])])


async def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--out", required=True, help="named turns CSV (hearing_id,start_ms,end_ms,display_name,method)")
    ap.add_argument("--respect-locks", action="store_true", help="skip human-labelled turns, as the live run does")
    args = ap.parse_args()
    rows, total = [], {"named_minutes": 0.0, "eligible_minutes": 0.0}
    for p in args.captures:
        cap = load(p)
        stats, turns = await replay_one(cap, respect_locks=args.respect_locks)
        rows.append((cap, turns))
        total["named_minutes"] += stats["named_total_minutes"]
        total["eligible_minutes"] += stats["eligible_minutes"]
    write_named(args.out, rows)
    print(json.dumps({"hearings": len(rows), **{k: round(v, 1) for k, v in total.items()}}))


if __name__ == "__main__":
    asyncio.run(_main())
