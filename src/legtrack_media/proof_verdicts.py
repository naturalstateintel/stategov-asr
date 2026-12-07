"""Write human verdicts on proof-page clips back into the transcript.

The stategov-for proof pages show short hearing clips under a speaker's name. Before a
clip can show, a person watches it and records a verdict in that repo's confirmed.json
(yes, no, mixed, unsure). `build/export_verdicts.py` there writes the verdicts as JSONL,
one clip per line, with the hearing id, the clip window and the person the clip claimed.
This module applies those verdicts to `transcript_segments`, so the next reader of the
hearing (The Floor, search, moments, the next proof page) sees the corrected names.

Rules
- A segment belongs to a clip when at least 80% of its time is inside the clip window.
- yes: segments that speaker v2 named as the same person, and unnamed segments, become
  `manual` with that person. Segments already `manual` or `mixed` are left alone and
  counted as a second human confirmation. A segment that names someone else is left
  alone and reported, because the verdict was about the clip, not that line.
  For a non-legislator (no legislator id) only segments already carrying an outside
  speaker with the same name are promoted.
- no: segments that carry the rejected person, by any method (manual included: the
  2026-11-03 review found wrong names from the June cluster review), become `unknown`
  with a `swipe_reject` marker, the same marker the swipe deck writes, so speaker v2
  never puts that name back (`speakers/v2/live.py`).
- mixed, unsure: no transcript change.
- `--rename KEY NAME LEGISLATOR_ID` queues a card in the owner's swipe "Reader renames"
  deck for a clip a reviewer re-identified, so the new name lands only after one more
  human yes.

Nothing enrolls into any voice library. Every segment a run changes is written to a backup
JSON first, and `--restore BACKUP` puts those rows back exactly (it refuses rows changed
since). Dry run by default; `--apply` writes.

    python -m legtrack_media.proof_verdicts verdicts.jsonl --by admin@example.org
    python -m legtrack_media.proof_verdicts verdicts.jsonl --by admin@example.org --apply
    python -m legtrack_media.proof_verdicts --restore ~/stategov-asr/backups/proof_verdicts-<UTC>.json --apply
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from .models import ExternalSpeaker, ReviewCard, TranscriptSegment
from .speakers.turns import rebuild_turns_for_hearing

HUMAN_METHODS = ("manual", "mixed")  # swipe.HUMAN_METHODS
AUTO_METHOD = "speaker_v2"  # swipe.AUTO_METHOD
REJECT_KIND = "swipe_reject"  # swipe.REJECT_KIND, read by speakers/v2/live.py
REPAIR_KEY = "segment_repair"  # speakers.segment_repair.EVIDENCE_KEY
CONFIRM_KIND = "proof_clip"
MIN_INSIDE = 0.8
BACKUP_DIR = Path(os.environ.get("PROOF_VERDICTS_BACKUP_DIR", "~/stategov-asr/backups")).expanduser()


def _norm(name: str | None) -> str:
    name = re.sub(r"^(sen\.|rep\.|senator|representative)\s+", "", (name or "").strip(), flags=re.I)
    return re.sub(r"\s+", " ", name).casefold()


def _inside(seg: Any, start: int, end: int) -> bool:
    dur = max(1, int(seg.end_ms) - int(seg.start_ms))
    overlap = min(int(seg.end_ms), end) - max(int(seg.start_ms), start)
    return overlap / dur >= MIN_INSIDE


def _snap(s: TranscriptSegment) -> dict:
    return {"idx": int(s.idx), "start_ms": int(s.start_ms), "text_sha": _text_sha(s),
            "source_method": s.source_method,
            "legislator_id": str(s.legislator_id) if s.legislator_id else None,
            "external_speaker_id": str(s.external_speaker_id) if s.external_speaker_id else None,
            "confidence": s.confidence, "evidence": s.evidence}


def _text_sha(s: Any) -> str:
    return hashlib.sha1(" ".join((s.text or "").split()).encode()).hexdigest()[:10]


def _segment_print(s: Any) -> str:  # swipe.segment_print
    raw = (getattr(s, "text_corrections", None) or {}).get("raw_text") or s.text or ""
    return f"{int(s.start_ms)}:{hashlib.sha1(' '.join(raw.split()).encode()).hexdigest()[:10]}"


def _keep_repair(old: dict | None, new: dict) -> dict:
    if isinstance(old, dict) and REPAIR_KEY in old:
        new[REPAIR_KEY] = old[REPAIR_KEY]
    return new


async def _ext_names(db: AsyncSession, ids: set) -> dict:
    if not ids:
        return {}
    rows = await db.execute(select(ExternalSpeaker.id, ExternalSpeaker.display_name)
                            .where(ExternalSpeaker.id.in_(ids)))
    return {r[0]: r[1] for r in rows}


async def plan(db: AsyncSession, rows: list[dict], by: str, now: datetime) -> tuple[list[dict], Counter, list[str]]:
    """Decide, per clip, what changes. Returns (changes, counts, notes). Locks the rows."""
    changes, counts, notes = [], Counter(), []
    for r in rows:
        hid = uuid.UUID(r["hearing_id"])
        start, end = int(r["start_ms"]), int(r["end_ms"])
        overlap = list((await db.execute(select(TranscriptSegment).where(
            TranscriptSegment.hearing_id == hid, TranscriptSegment.end_ms > start,
            TranscriptSegment.start_ms < end).order_by(TranscriptSegment.idx).with_for_update())).scalars())
        segs = [s for s in overlap if _inside(s, start, end)]
        if not segs:
            # The clip is a slice of longer lines; the reviewer did not hear the rest of them.
            methods = "+".join(sorted({s.source_method for s in overlap})) or "none"
            counts[f"{r['verdict']}_clip_inside_longer_lines_{methods}"] += 1
            notes.append(f'{r["key"]} {r["speaker"]}: clip is part of longer lines ({methods}); left alone')
            continue
        verdict, leg = r["verdict"], r.get("legislator_id")
        exts = await _ext_names(db, {s.external_speaker_id for s in segs if s.external_speaker_id})
        stamp = {"source": CONFIRM_KIND, "key": r["key"], "by": by, "at": now.isoformat()}

        def is_claimed(s: TranscriptSegment, leg: str | None = leg, exts: dict = exts, r: dict = r) -> bool:
            if leg:
                return str(s.legislator_id or "") == str(leg)
            return bool(s.external_speaker_id) and _norm(exts.get(s.external_speaker_id)) == _norm(r["speaker"])

        if verdict in ("mixed", "unsure"):
            counts[f"{verdict}_left_alone"] += 1
            continue
        for s in segs:
            if verdict == "yes":
                if s.source_method in HUMAN_METHODS:
                    counts["yes_second_confirm" if is_claimed(s) or s.source_method == "mixed" else "yes_human_other_name"] += 1
                    if s.source_method == "manual" and not is_claimed(s):
                        notes.append(f'{r["key"]} idx {s.idx}: verified as someone else, clip said {r["speaker"]}; left alone')
                    continue
                if s.legislator_id or s.external_speaker_id:
                    if not is_claimed(s):
                        counts["yes_auto_other_name"] += 1
                        notes.append(f'{r["key"]} idx {s.idx}: auto name differs from {r["speaker"]}; left alone')
                        continue
                elif not leg:
                    counts["yes_unnamed_outside_speaker"] += 1
                    continue
                if (s.evidence or {}).get("kind") == REJECT_KIND and (s.evidence or {}).get("identity_key") == f"leg:{leg}":
                    counts["yes_conflicts_with_reject"] += 1
                    notes.append(f'{r["key"]} idx {s.idx}: an earlier reject of this person; left alone')
                    continue
                changes.append({"seg": s, "prior": _snap(s), "hearing_id": hid, "action": "confirm",
                                "legislator_id": uuid.UUID(leg) if leg else None,
                                "external_speaker_id": None if leg else s.external_speaker_id,
                                "evidence": _keep_repair(s.evidence, {"kind": CONFIRM_KIND, "verdict": "yes",
                                                                      "prior_method": s.source_method, **stamp})})
                counts[f"yes_{s.source_method}_to_manual"] += 1
            elif verdict == "no":
                if not is_claimed(s):
                    counts["no_segment_not_that_person"] += 1
                    continue
                ident = f"leg:{leg}" if leg else (s.evidence or {}).get("identity_key")
                changes.append({"seg": s, "prior": _snap(s), "hearing_id": hid, "action": "reject",
                                "legislator_id": None, "external_speaker_id": None,
                                "evidence": _keep_repair(s.evidence, {"kind": REJECT_KIND, "identity_key": ident,
                                                                      "verdict": "no", "actual": r.get("actual") or None,
                                                                      "prior_method": s.source_method, **stamp})})
                counts[f"no_{s.source_method}_to_unknown"] += 1
    return changes, counts, notes


def apply_changes(changes: list[dict]) -> set:
    touched = set()
    for c in changes:
        s = c["seg"]
        if c["action"] == "confirm":
            s.legislator_id, s.external_speaker_id = c["legislator_id"], c["external_speaker_id"]
            s.source_method = "manual"
        else:
            s.legislator_id, s.external_speaker_id = None, None
            s.source_method = "unknown"
        s.evidence = c["evidence"]
        touched.add(c["hearing_id"])
    return touched


async def queue_rename(db: AsyncSession, row: dict, name: str, legislator_id: str, by: str) -> int | None:
    hid = uuid.UUID(row["hearing_id"])
    start, end = int(row["start_ms"]), int(row["end_ms"])
    segs = [s for s in (await db.execute(select(TranscriptSegment).where(
        TranscriptSegment.hearing_id == hid, TranscriptSegment.end_ms > start,
        TranscriptSegment.start_ms < end).order_by(TranscriptSegment.idx))).scalars() if _inside(s, start, end)]
    if not segs:
        return None
    note = row.get("actual") or ""
    return (await db.execute(pg_insert(ReviewCard).values(
        deck="rename", kind="speaker", hearing_id=hid, segment_idxs=[int(s.idx) for s in segs],
        start_ms=start, end_ms=end, proposed_name=name, role="Senator" if "sen" in name.lower()[:4] else None,
        evidence=f'Proof-clip review {row.get("at")}: not {row["speaker"]}' + (f' ("{note}")' if note else ""),
        legislator_id=uuid.UUID(legislator_id), identity_key=f"leg:{legislator_id}", source=CONFIRM_KIND,
        source_ref=row["key"], dedupe_key=f"proofclip-rename:{row['key']}:{legislator_id}", sort_key=100.0,
        meta={"prints": {str(int(s.idx)): _segment_print(s) for s in segs}, "requested_by": by},
    ).on_conflict_do_nothing(index_elements=[ReviewCard.dedupe_key]).returning(ReviewCard.id))).scalar()


async def restore(db: AsyncSession, backup: dict) -> tuple[int, int, set]:
    done = refused = 0
    touched = set()
    for h, snaps in backup["hearings"].items():
        hid = uuid.UUID(h)
        cur = {int(s.idx): s for s in (await db.execute(select(TranscriptSegment).where(
            TranscriptSegment.hearing_id == hid, TranscriptSegment.idx.in_([p["idx"] for p in snaps]))
            .with_for_update())).scalars()}
        for p in snaps:
            s = cur.get(p["idx"])
            after = backup["after"].get(f'{h}:{p["idx"]}')
            if s is None or _text_sha(s) != p["text_sha"] or (after and s.evidence != after):
                refused += 1
                continue
            s.source_method = p["source_method"]
            s.legislator_id = uuid.UUID(p["legislator_id"]) if p["legislator_id"] else None
            s.external_speaker_id = uuid.UUID(p["external_speaker_id"]) if p["external_speaker_id"] else None
            s.confidence, s.evidence = p["confidence"], p["evidence"]
            done += 1
            touched.add(hid)
    return done, refused, touched


def _db_url() -> str:
    url = os.environ.get("MEDIA_DATABASE_URL") or os.environ.get("DATABASE_URL") or ""
    if not url:
        sys.exit("set MEDIA_DATABASE_URL (the Postgres-Media connection string)")
    return re.sub(r"^postgres(ql)?(\+\w+)?://", "postgresql+asyncpg://", url)


async def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("verdicts", nargs="?", help="JSONL from stategov-for build/export_verdicts.py")
    ap.add_argument("--by", default="admin@example.org")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--rename", nargs=3, action="append", default=[], metavar=("KEY", "NAME", "LEGISLATOR_ID"))
    ap.add_argument("--restore", help="backup JSON written by an earlier --apply")
    a = ap.parse_args(argv)
    engine = create_async_engine(_db_url(), pool_pre_ping=True)
    session = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime.now(UTC)
    async with session() as db:
        if a.restore:
            done, refused, touched = await restore(db, json.loads(Path(a.restore).read_text()))
            for h in touched:
                await db.flush()
                await rebuild_turns_for_hearing(db, h)
            print(f"restore: {done} segments back, {refused} refused (changed since)")
            await (db.commit() if a.apply else db.rollback())
            print("applied" if a.apply else "dry run, nothing written")
            return
        rows = [json.loads(line) for line in Path(a.verdicts).read_text().splitlines() if line.strip()]
        changes, counts, notes = await plan(db, rows, a.by, now)
        print(f"{len(rows)} clips, verdicts {dict(Counter(r['verdict'] for r in rows))}")
        for k, v in sorted(counts.items()):
            print(f"  {k}: {v}")
        for n in notes:
            print("  note:", n)
        per_hearing = defaultdict(list)
        for c in changes:
            per_hearing[str(c["hearing_id"])].append(c["prior"])
        print(f"{len(changes)} segment changes on {len(per_hearing)} hearings")
        by_key = {r["key"]: r for r in rows}
        if a.apply and changes:
            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            path = BACKUP_DIR / f"proof_verdicts-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
            backup = {"made_at": now.isoformat(), "by": a.by, "hearings": per_hearing,
                      "after": {f'{c["hearing_id"]}:{int(c["seg"].idx)}': c["evidence"] for c in changes}}
            path.write_text(json.dumps(backup, default=str, indent=1))
            print(f"backup: {path}")
        touched = apply_changes(changes)
        await db.flush()
        if a.apply:  # a dry run skips the turn rebuild; it only matters once rows change
            for h in touched:
                await rebuild_turns_for_hearing(db, h)
        for key, name, leg in a.rename:
            if key not in by_key:
                sys.exit(f"--rename: {key} is not in the verdicts file")
            cid = await queue_rename(db, by_key[key], name, leg, a.by)
            print(f"rename card for {key} -> {name}: {cid or 'already queued'}")
        await (db.commit() if a.apply else db.rollback())
        print("applied" if a.apply else "dry run, nothing written")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
