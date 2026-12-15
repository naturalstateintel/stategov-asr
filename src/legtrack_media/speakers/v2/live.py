"""Speaker-ID v2 live mode (SPEAKER_V2_MODE=live): names reach the segments.

Off unless Tal switches the mode on, and needs migration 0025 (the 'speaker_v2'
source_method) applied first. What it writes, per hearing, after the shadow
writes in run.py:

- Auto-tier names (tiers.py) go onto segments that are still 'unknown', with
  source_method='speaker_v2' (or 'verified_auto' with migration 0032 and a live
  corroboration receipt) and the evidence {kind, method, score, tier,
  identity_key, run_at, prior_confidence}. A human verdict (manual / mixed) is
  never touched. A v1 name (voice_match / evidence) is left alone too, unless
  the caller passes replace_v1 (the backfill's --replace-v1): then an auto-tier
  name also replaces it, and the evidence keeps what it replaced under "prior"
  {source_method, legislator_id, external_speaker_id, evidence} so a revert puts
  the v1 name back. Where v2 abstains, the v1 name stays as it was. A later
  plain re-run (the worker) may again replace a v1 name an earlier run replaced,
  so the reset survives a re-run without widening to new v1 segments.
- Every v2 name (both tiers) becomes a candidate on the label's pending review
  row (source 'speaker_v2'), so an operator sees it as a suggestion.
- Turns are rebuilt so the turn cache follows the segments.

`apply_stored` (CLI --apply-stored) re-applies a hearing's stored v2 result
(speaker_v2_turns) with no audio and no reader call: the tier, which the table
does not keep, is recomputed with the same rule and inputs a run uses (witness
list, known external speakers, the voice library without this hearing, the
segment text). It refuses turns older than the hearing's last ingest or than
--since, and a hearing the worker may be on. With --replace-v1 this applies the
v1 replacement without a second reader pass.

Re-runs replace: the hearing's earlier v2 names are put back first (to 'unknown',
or to the v1 name they replaced). Everything is reversible (`revert_live`, or the CLI:
python -m legtrack_media.speakers.v2.live --revert [--hearing ID]). An external
speaker row is created only for an auto-tier name, and auto-tier external names
are vetted (witness list, known speaker or voice library), never ASR alone.
"""
from __future__ import annotations

import argparse
import asyncio
import uuid
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import Uuid, cast, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ...config import get_settings
from ...models import (
    ExternalSpeaker,
    Hearing,
    HearingWitness,
    SpeakerReviewQueue,
    SpeakerV2Turn,
    TranscriptSegment,
)
from ..evidence.injection import _existing_key, _upsert_external_speaker
from ..segment_repair import not_repair_piece
from ..turns import rebuild_turns_for_hearing
from .library import LibraryStore, entries_from
from .reader import ext_identity
from .tiers import AUTO, assign_tiers, witness_names

LIVE_METHOD = "speaker_v2"
V1_METHODS = ("voice_match", "evidence")
SWIPE_REJECT_KIND = "swipe_reject"  # swipe.REJECT_KIND
CANDIDATE_SOURCE = "speaker_v2"
LABEL_SHARE = 0.5  # one identity must hold this share of a label's v2-named time to be its candidate


def writable_methods(replace_v1: bool = False) -> tuple[str, ...]:
    """The segment source_methods v2 may name over. Never a human one."""
    return ("unknown", LIVE_METHOD, "verified_auto") + (V1_METHODS if replace_v1 else ())


def plan_writes(turn_rows: list[dict], seg_methods: dict[int, str], replace_v1: bool = False,
                replaced_before: frozenset[int] | set[int] = frozenset()) -> list[dict]:
    """The turn rows to write: auto tier, on a segment that is unknown (or holds an
    earlier v2 name, which the re-run replaces; or a v1 name, with replace_v1 or
    where an earlier v2 run already replaced it, so a plain re-run keeps the reset). Pure."""
    ok = writable_methods(replace_v1)
    return [r for r in turn_rows
            if r.get("tier") == AUTO and (
                seg_methods.get(int(r["segment_idx"])) in ok
                or (int(r["segment_idx"]) in replaced_before and seg_methods.get(int(r["segment_idx"])) in V1_METHODS))]


def label_candidates(turn_rows: list[dict], labels: dict[int, str], ms: dict[int, int]) -> dict[str, dict]:
    """diarization label -> one candidate: the identity holding at least half of
    the label's v2-named speech time. Pure."""
    by: dict[str, dict[str, list]] = defaultdict(dict)
    for r in turn_rows:
        lab = labels.get(int(r["segment_idx"]))
        if not lab or not lab.strip() or lab.strip().casefold() == "unidentified speaker":
            continue
        d = ms.get(int(r["segment_idx"]), 0)
        a = by[lab].setdefault(r["identity_key"], [0, [], r, 0])
        a[0] += d
        if r.get("score") is not None:
            a[1].append(float(r["score"]))
        a[3] += r.get("tier") == AUTO
    out = {}
    for lab, ids in by.items():
        total = sum(a[0] for a in ids.values())
        got, scores, r, n_auto = max(ids.values(), key=lambda a: a[0])
        if not total or got / total < LABEL_SHARE:
            continue
        cand = {
            "source": CANDIDATE_SOURCE,
            "name": r["display_name"],
            "tier": AUTO if n_auto else "suggest",
            "reasons": [f"Speaker ID v2 ({r['method']}): {round(100 * got / total)}% of this voice's named time"],
        }
        if scores:
            cand["similarity"] = round(sum(scores) / len(scores), 3)
        if r.get("legislator_id"):
            cand["legislator_id"] = str(r["legislator_id"])
        out[lab] = cand
    return out


async def revert_live(db: AsyncSession, hearing_id: uuid.UUID | None = None) -> int:
    """Put v2 names back (one hearing, or all): to the v1 name a v2 name replaced,
    else to 'unknown'. Returns rows reverted."""
    def scoped(q):
        q = q.where(TranscriptSegment.source_method.in_((LIVE_METHOD, "verified_auto")))
        return q if hearing_id is None else q.where(TranscriptSegment.hearing_id == hearing_id)

    ev = TranscriptSegment.evidence
    prior_conf = ev["prior_confidence"].as_float()
    restored = await db.execute(scoped(update(TranscriptSegment)).where(ev.has_key("prior")).values(
        source_method=ev[("prior", "source_method")].astext,
        legislator_id=cast(ev[("prior", "legislator_id")].astext, Uuid),
        external_speaker_id=cast(ev[("prior", "external_speaker_id")].astext, Uuid),
        confidence=prior_conf, evidence=ev[("prior", "evidence")],
    ).execution_options(synchronize_session=False))
    res = await db.execute(scoped(update(TranscriptSegment)).values(
        source_method="unknown", legislator_id=None, external_speaker_id=None,
        confidence=prior_conf, evidence=None,
    ).execution_options(synchronize_session=False))
    return (restored.rowcount or 0) + (res.rowcount or 0)


def _prior(seg) -> dict:
    """What a v2 name replaces on a v1-named segment, for the revert."""
    out = {"source_method": seg.source_method,
           "legislator_id": str(seg.legislator_id) if seg.legislator_id else None,
           "external_speaker_id": str(seg.external_speaker_id) if seg.external_speaker_id else None}
    if seg.evidence is not None:
        out["evidence"] = seg.evidence
    return out


async def apply_live(db: AsyncSession, hearing_id: uuid.UUID, turn_rows: list[dict],
                     replace_v1: bool = False, intros: dict | None = None) -> dict:
    """Write one hearing's v2 result to the segments and review queue (see module doc)."""
    replaced_before = set((await db.execute(select(TranscriptSegment.idx).where(
        TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.source_method.in_((LIVE_METHOD, "verified_auto")),
        TranscriptSegment.evidence.has_key("prior")))).scalars())
    reverted = await revert_live(db, hearing_id)
    segs = (await db.execute(select(
        TranscriptSegment.idx, TranscriptSegment.source_method, TranscriptSegment.confidence,
        TranscriptSegment.diarization_label, TranscriptSegment.start_ms, TranscriptSegment.end_ms,
        TranscriptSegment.legislator_id, TranscriptSegment.external_speaker_id, TranscriptSegment.evidence,
    ).where(TranscriptSegment.hearing_id == hearing_id))).all()
    by_idx = {int(s.idx): s for s in segs}
    # A segment whose auto name a reviewer rejected (swipe review) stays unnamed by v2.
    methods = {i: s.source_method for i, s in by_idx.items()
               if (s.evidence or {}).get("kind") != SWIPE_REJECT_KIND}
    written = replaced = 0
    ext_ids: dict[str, uuid.UUID] = {}
    for r in plan_writes(turn_rows, methods, replace_v1, replaced_before):
        i = int(r["segment_idx"])
        leg = r.get("legislator_id")
        ext = None
        if leg is None:
            if r["identity_key"] not in ext_ids:
                ext_ids[r["identity_key"]] = await _upsert_external_speaker(db, r["display_name"], created_by=LIVE_METHOD)
            ext = ext_ids[r["identity_key"]]
        seg = by_idx[i]
        evidence = {"kind": LIVE_METHOD, "method": r["method"], "score": r.get("score"), "tier": r["tier"],
                    "identity_key": r["identity_key"], "run_at": r["run_at"].isoformat(),
                    "prior_confidence": seg.confidence}
        if r.get("verification") and r["method"] != "short-inherit":
            evidence["verification"] = r["verification"]
        if (intros or {}).get(i):
            evidence["self_identified"] = intros[i]
        if seg.source_method in V1_METHODS or seg.evidence:
            evidence["prior"] = _prior(seg)
        res = await db.execute(update(TranscriptSegment).where(
            TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.idx == i,
            TranscriptSegment.source_method == seg.source_method, not_repair_piece(),
            TranscriptSegment.evidence["kind"].astext.is_distinct_from(SWIPE_REJECT_KIND),
        ).values(
            legislator_id=leg, external_speaker_id=ext, source_method="verified_auto" if "verification" in evidence else LIVE_METHOD, confidence=r.get("score"),
            evidence=evidence,
        ).execution_options(synchronize_session=False))
        written += res.rowcount or 0
        replaced += (res.rowcount or 0) if seg.source_method in V1_METHODS else 0

    # Unvetted self-introductions carry provenance without minting an identity.
    for i, info in (intros or {}).items():
        if methods.get(i) == "unknown":
            await db.execute(update(TranscriptSegment).where(
                TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.idx == i,
                TranscriptSegment.source_method == "unknown", not_repair_piece(),
                TranscriptSegment.evidence["kind"].astext.is_distinct_from(SWIPE_REJECT_KIND),
            ).values(evidence={**(by_idx[i].evidence or {}), "self_identified": info})
                .execution_options(synchronize_session=False))
    cands = label_candidates(turn_rows, {int(s.idx): s.diarization_label for s in segs if s.diarization_label},
                             {int(s.idx): int(s.end_ms) - int(s.start_ms) for s in segs})
    suggested = 0
    for row in (await db.execute(select(SpeakerReviewQueue).where(
            SpeakerReviewQueue.hearing_id == hearing_id, SpeakerReviewQueue.status == "pending"))).scalars():
        old = [c for c in (row.candidates or []) if c.get("source") != CANDIDATE_SOURCE]
        c = cands.get(row.diarization_label)
        new = old + ([c] if c and _existing_key(c) not in {_existing_key(o) for o in old} else [])
        if new != (row.candidates or []):
            row.candidates = new  # reassign so the JSONB is flagged dirty
        suggested += len(new) - len(old)
    await db.flush()
    turns = await rebuild_turns_for_hearing(db, hearing_id)
    return {"reverted": reverted, "written": written, "replaced_v1": replaced, "suggested": suggested,
            "turns": turns}


class StoredTurnsStale(Exception):  # noqa: N818 - a refusal, not an error
    pass


async def apply_stored(db: AsyncSession, hearing_id: uuid.UUID, replace_v1: bool = False,
                       since: datetime | None = None, library: tuple[dict, dict, set] | None = None) -> dict:
    """Re-apply a hearing's stored v2 result (see module doc). `library`: (per, names,
    single) as LibraryStore.load leaves them, to load the library once for many hearings."""
    hearing = await db.get(Hearing, hearing_id)
    stored = list((await db.execute(select(SpeakerV2Turn).where(
        SpeakerV2Turn.hearing_id == hearing_id))).scalars())
    if hearing is None or not stored:
        raise StoredTurnsStale("no stored v2 turns")
    run_at = min(t.run_at for t in stored)
    if hearing.ingest_status_at and hearing.ingest_status_at > run_at:
        raise StoredTurnsStale("transcript changed after the v2 run")
    if since and run_at < since:
        raise StoredTurnsStale(f"v2 turns are from {run_at.isoformat()}, before --since")
    rows = [{"segment_idx": t.segment_idx, "identity_key": t.identity_key, "display_name": t.display_name,
             "legislator_id": t.legislator_id, "method": t.method, "score": t.score, "run_at": t.run_at}
            for t in stored]
    store = LibraryStore(db)
    if library is None:
        per, names = await store.load()
        library = (per, names, store.single)
    per, _names, single = library
    ent = entries_from(per, await store.twins(hearing_id), single=single)
    wrows = (await db.execute(select(HearingWitness.name, HearingWitness.raw_text).where(
        HearingWitness.hearing_id == hearing_id))).all()
    wit = witness_names([n or "" for n, _ in wrows], [r or "" for _, r in wrows])
    known = [n for n in (await db.execute(select(ExternalSpeaker.display_name))).scalars() if n and n.strip()]
    text_of = dict((await db.execute(select(TranscriptSegment.idx, TranscriptSegment.text).where(
        TranscriptSegment.hearing_id == hearing_id))).all())
    if any(int(r["segment_idx"]) not in text_of for r in rows):
        raise StoredTurnsStale("a stored turn's segment is gone")
    assign_tiers(rows, {ext_identity(n.strip()).key for n in wit + known} | set(ent), text_of, wit)
    flags = (hearing.post_processing_flags or {}).get("speaker_v2", {})
    intros = {}
    if flags.get("run_at") == run_at.isoformat():
        intros = {item["segment_idx"]: item for item in flags.get("self_intros", [])}
        verification = flags.get("auto_verify", {})
        if (flags.get("mode") == "live" and verification.get("mode") == "live"
                and get_settings().speaker_v2_auto_verify_mode == "live"):
            for row in rows:
                receipt = verification["receipts"].get(str(row["segment_idx"]))
                if receipt and receipt["key"] == row["identity_key"] and row["method"] != "short-inherit":
                    row.update(tier=AUTO, verification=receipt)
    out = await apply_live(db, hearing_id, rows, replace_v1=replace_v1, intros=intros)
    return {**out, "auto_turns": sum(r["tier"] == AUTO for r in rows), "stored_turns": len(rows)}


async def _main() -> None:
    from ...db import session_scope

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--revert", action="store_true",
                     help="put v2 names back (to unknown, or the v1 name they replaced)")
    act.add_argument("--apply-stored", action="store_true",
                     help="re-apply stored v2 turns with no reader call (see module doc)")
    p.add_argument("--replace-v1", action="store_true", help="with --apply-stored: also replace v1 names")
    p.add_argument("--since", type=datetime.fromisoformat,
                   help="with --apply-stored: refuse v2 turns older than this (ISO time)")
    p.add_argument("--hearing", type=uuid.UUID, action="append", help="one hearing; repeatable (default: all)")
    a = p.parse_args()
    if a.apply_stored:
        await _apply_stored_main(a, session_scope)
        return
    async with session_scope() as db:
        q = select(TranscriptSegment.hearing_id).where(TranscriptSegment.source_method.in_((LIVE_METHOD, "verified_auto"))).distinct()
        hearings = a.hearing or list((await db.execute(q)).scalars())
        n = 0
        for h in hearings:
            n += await revert_live(db, h)
            await rebuild_turns_for_hearing(db, h)
    print(f"reverted {n} segments in {len(hearings)} hearings")


async def _apply_stored_main(a, session_scope) -> None:
    from .backfill import worker_busy

    since = a.since.replace(tzinfo=a.since.tzinfo or UTC) if a.since else None
    async with session_scope() as db:
        hearings = a.hearing or list((await db.execute(
            select(SpeakerV2Turn.hearing_id).distinct())).scalars())
        store = LibraryStore(db)
        per, names = await store.load()
        library = (per, names, store.single)
    totals: dict[str, int] = defaultdict(int)
    for h in hearings:
        async with session_scope() as db:  # one transaction per hearing
            hearing = await db.get(Hearing, h)
            busy = worker_busy(hearing, datetime.now(UTC)) if hearing else "no hearing"
            if busy:
                print(f"{h}\tskip\t{busy}", flush=True)
                totals["skipped"] += 1
                continue
            try:
                out = await apply_stored(db, h, a.replace_v1, since, library)
            except StoredTurnsStale as e:
                print(f"{h}\tskip\t{e}", flush=True)
                totals["skipped"] += 1
                continue
        print(f"{h}\tok\t{out}", flush=True)
        for k in ("written", "replaced_v1", "reverted"):
            totals[k] += out[k]
    print(dict(totals))


if __name__ == "__main__":
    asyncio.run(_main())
