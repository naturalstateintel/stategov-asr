"""Speaker-ID v2 orchestration for one hearing: embed, read, fuse, record.

Shadow writes go to speaker_v2_turns, voice_library_v2 and the
post_processing_flags["speaker_v2"] telemetry key, nothing else: never
transcript_segments, speaker_review_queue or voice_profiles. Live mode (live.py,
switched on only by Tal) also puts auto-tier names on still-unknown segments and
every name on the review queue. Human verdicts (manual / mixed segments) are
left out entirely, so v2 neither names nor learns from them.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ...config import get_settings
from ...models import ExternalSpeaker
from ..evidence.patterns import intro_metadata
from ..segment_repair import is_repair_piece
from .agenda import agenda_roster
from .chair import ChairParams, chair_step
from .fusion import MIN_TURN_MS, FusionParams, anchor_groups, mixed_guard, name_hearing, nonspeech
from .library import LibraryStore
from .reader import (
    Identity,
    ext_identity,
    read_hearing_claims,
    reader_enabled,
    reader_label,
    verify,
)
from .short import inherit_short
from .signals import mark_regex_only, merge_llm, merge_spellings, regex_signals
from .tiers import AUTO, addresses, assign_tiers, witness_names
from .turn_embed import embed_turns
from .verify import corroborate
from .visual_ocr import VisualOCRResult, run_visual_ocr

log = logging.getLogger("media.speaker_v2")

HUMAN_METHODS = {"manual", "mixed"}
FLAG_KEY = "speaker_v2"


async def load_inputs(hearing: Any, db: AsyncSession) -> tuple[list[Any], list[dict], list[dict]]:
    """Segments, roster and witnesses for one hearing, as the worker/backfill pass them.
    Roster = the jurisdiction's legislators with the committee's members flagged."""
    from ...models import HearingWitness, TranscriptSegment
    from ...platform import get_committee_members, get_hearing_detail, get_legislators

    segments = list((await db.execute(
        select(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing.id)
        .order_by(TranscriptSegment.idx.asc())
    )).scalars())
    witnesses = [
        {"name": w.name, "title": w.title, "org": w.org, "raw_text": w.raw_text}
        for w in (await db.execute(
            select(HearingWitness).where(HearingWitness.hearing_id == hearing.id)
        )).scalars()
    ]
    juris = getattr(hearing, "jurisdiction", None)
    legs = await get_legislators(juris)
    role: dict[str, str] = {}
    hdate = getattr(hearing, "date", None)
    if hearing.committee_id_ext and hdate:
        # Session-scoped roster (as hearing attribution reads it): the chair changes
        # between sessions, and an unscoped roster is the newest one, not this one.
        members = await get_committee_members(hearing.committee_id_ext, as_of=getattr(hdate, "isoformat", lambda: str(hdate))(),
                                              jurisdiction=juris)
        role = {str(m["legislator_id"]): str(m.get("role") or "member") for m in members if m.get("legislator_id")}
    meeting = getattr(hearing, "platform_scheduled_meeting_id", None)
    if not role and meeting:
        # No session-scoped roster: read the member block of the meeting's own
        # published agenda instead (also covers both committees of a joint meeting).
        detail = await get_hearing_detail(str(meeting))
        role = agenda_roster((detail or {}).get("agenda_text"), legs)
        if not role:
            role = await interim_roster(hearing, detail, juris)
    roster = [{**r, "committee": str(r.get("id")) in role, "role": role.get(str(r.get("id")))} for r in legs]
    return segments, roster, witnesses


# A meeting of two chambers' committees ("... - SENATE AND HOUSE", "ENERGY - JOINT").
_JOINT_RE = re.compile(r"SENATE\s*(?:AND|&)\s*HOUSE|HOUSE\s*(?:AND|&)\s*SENATE|\bJOINT\b", re.I)


async def interim_roster(hearing: Any, detail: dict | None, juris: str | None) -> dict[str, str]:
    """{legislator id: role} for the meeting's committee in the configured interim
    session, or {} when off, too old, or unknown. A joint meeting whose chair and
    co-chair seats are not from both chambers keeps its members but no chair:
    the committee row is one chamber's, and the other chamber's chair may preside."""
    from ...platform import get_committee_members

    s = get_settings()
    hdate = getattr(hearing, "date", None)
    if not (s.speaker_v2_interim_session and s.speaker_v2_interim_from and hdate):
        return {}
    if str(getattr(hdate, "isoformat", lambda: hdate)()) < s.speaker_v2_interim_from:
        return {}
    committee = (detail or {}).get("committee") or {}
    code = committee.get("arkleg_committee_id")
    if not code:
        return {}
    members = await get_committee_members(code, jurisdiction=juris, session_code=s.speaker_v2_interim_session)
    role = {str(m["legislator_id"]): str(m.get("role") or "member") for m in members if m.get("legislator_id")}
    chairs = {m.get("chamber") for m in members if m.get("role") in ("chair", "co_chair")}
    names = f"{getattr(hearing, 'title', '') or ''} {(detail or {}).get('description') or ''} {committee.get('name') or ''}"
    if _JOINT_RE.search(names) and not {"S", "H"} <= chairs:
        role = {k: ("member" if v in ("chair", "co_chair") else v) for k, v in role.items()}
    return role


def _uuid(v: str | None) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(v)) if v else None
    except ValueError:
        return None


async def run_speaker_v2(
    hearing: Any,
    db: AsyncSession,
    segments: list[Any],
    roster: list[dict],
    witnesses: list[dict],
    mode: str,
    *,
    embed=None,
    complete=None,
    dry_run: bool = False,
    params: FusionParams | None = None,
    turns_out: list | None = None,
    known: list[str] | None = None,
    library: tuple[dict, dict] | None = None,
    replace_v1: bool = False,
    visual_ocr=None,
) -> dict:
    """Run v2 on one hearing and return its telemetry.

    roster: jurisdiction legislators ({id, full_name, chamber}, `committee`: True for
    the hearing's committee members); witnesses: {name, title, org, raw_text}. `embed` and
    `complete` are injectable (tests). Heavy work happens before the first query,
    so the session is not held open across the embedding. `turns_out`, if given,
    receives the named turn rows (also on a dry run). `known` (external speaker
    names) and `library` ((entries, names) as LibraryStore.entries returns them)
    replace their DB reads, for offline replay (replay.py).
    """
    if mode == "off":
        return {"mode": "off"}
    if mode not in ("shadow", "live"):
        log.warning("  speaker_v2 mode %r not implemented; running as shadow", mode)
        mode = "shadow"
    t0 = time.monotonic()
    settings = get_settings()
    turns = sorted(segments, key=lambda s: int(s.idx))
    locked = {int(s.idx) for s in turns if (s.source_method or "") in HUMAN_METHODS}
    # Pieces moved by segment repair are never named and never teach the library.
    moved = {int(s.idx) for s in turns if is_repair_piece(getattr(s, "evidence", None))}
    rejected = {int(s.idx) for s in turns if (getattr(s, "evidence", None) or {}).get("kind") == "swipe_reject"}
    moved |= rejected
    turn_ms = {int(s.idx): int(s.end_ms) - int(s.start_ms) for s in turns}
    # Data-quality filter, always on: long near-wordless turns are silence/music.
    nonsp = {int(s.idx) for s in turns
             if int(s.idx) not in locked and nonspeech(turn_ms[int(s.idx)], s.text)}
    open_turns = [s for s in turns if int(s.idx) not in locked and int(s.idx) not in nonsp
                  and int(s.idx) not in moved]
    guard = bool(getattr(settings, "speaker_v2_mixed_guard", False))
    legs = [r for r in roster if r.get("id") and r.get("full_name")]
    wit_names = witness_names([w.get("name") or "" for w in witnesses], [w.get("raw_text") or "" for w in witnesses])

    # Voice (CPU, thread), transcript reader (network), and desk-nameplate OCR (Modal L4 + VLM) run side by side.
    embed = embed or embed_turns
    use_llm = reader_enabled(settings) or complete is not None
    ocr_mode = getattr(settings, "speaker_v2_visual_ocr_mode", "off")
    emb_task = (asyncio.to_thread(embed, hearing.audio_url, open_turns, return_windows=True) if guard
                else asyncio.to_thread(embed, hearing.audio_url, open_turns))
    ocr_fn = visual_ocr or run_visual_ocr
    ocr_task = (
        ocr_fn(hearing, turns, legs, list(known or ()), settings)
        if (visual_ocr is not None or ocr_mode in ("shadow", "live"))
        else None
    )
    if use_llm and ocr_task is not None:
        reading = read_hearing_claims(hearing, turns, legs, {str(r["id"]) for r in legs if r.get("committee")},
                                      [w for w in witnesses if (w.get("name") or "").strip()], complete)
        tv, (claims, llm_stats), ocr_res = await asyncio.gather(emb_task, reading, ocr_task)
    elif use_llm:
        reading = read_hearing_claims(hearing, turns, legs, {str(r["id"]) for r in legs if r.get("committee")},
                                      [w for w in witnesses if (w.get("name") or "").strip()], complete)
        tv, (claims, llm_stats) = await asyncio.gather(emb_task, reading)
        ocr_res = VisualOCRResult(stats={"mode": "off"})
    elif ocr_task is not None:
        tv, ocr_res = await asyncio.gather(emb_task, ocr_task)
        claims, llm_stats = [], {"skipped": "no_api_key"}
    else:
        tv, claims, llm_stats = await emb_task, [], {"skipped": "no_api_key"}
        ocr_res = VisualOCRResult(stats={"mode": "off"})
    wins: dict = {}
    if guard:
        tv, wins = tv
    tv = {int(i): v for i, v in tv.items() if int(i) not in locked and int(i) not in nonsp
          and int(i) not in moved}

    if known is None:
        known = [n for n in (await db.execute(select(ExternalSpeaker.display_name))).scalars() if n and n.strip()]
    store = LibraryStore(db)
    ent, lib_names = library if library is not None else await store.entries(hearing.id)

    cues = {}
    external = [name for key, (name, _) in lib_names.items() if key in ent and key.startswith("ext:")]
    rows, ids = regex_signals(turns, legs, wit_names, known + external, cues=cues)
    regex_counts = {"regex_text": sum(1 for r in rows.values() if r["text"]),
                    "regex_intro": sum(1 for r in rows.values() if r["intro"])}
    conflicts: set[int] = set()
    llm_ok, dropped = verify(claims, turns, legs, wit_names, known, conflicts=conflicts) if claims else ({}, {})
    merge = merge_llm(rows, ids, llm_ok)
    merge["spellings_merged"] = merge_spellings(rows, ids, wit_names + known)
    if use_llm and llm_stats.get("chunks", 0) > llm_stats.get("chunks_failed", 0):
        merge["regex_only"] = mark_regex_only(rows, llm_ok)
    if ocr_mode == "live" and isinstance(ocr_res, VisualOCRResult):
        conflicts.update(ocr_res.conflicts)
        for i, ident in ocr_res.turn_signals.items():
            if i in locked or i in moved:
                continue
            ids.setdefault(ident.key, ident)
            row = rows.setdefault(i, {"text": "", "intro": ""})
            existing = {k for k in (row.get("text"), row.get("intro")) if k}
            if existing and existing != {ident.key}:
                row["conflict"] = True
                conflicts.add(i)
            else:
                row["video"] = ident.key
            if i in ocr_res.turn_receipts:
                cues.setdefault(i, []).append(ocr_res.turn_receipts[i])
    sig = {i: r for i, r in rows.items() if i not in locked and i not in moved}
    if use_llm:
        llm_stats = {"model": reader_label(settings), **llm_stats,
                     "accepted": len(llm_ok), "dropped": dropped}

    p = params or FusionParams()
    chair_fn = None
    chair_dbg: dict = {}
    if getattr(settings, "speaker_v2_chair", False):
        cp = ChairParams(role=bool(getattr(settings, "speaker_v2_chair_role", False)))
        texts = [s.text or "" for s in turns]
        cue_texts = {int(s.idx): s.text or "" for s in turns}

        room_present = (ocr_res.room_present if (ocr_mode == "live" and isinstance(ocr_res, VisualOCRResult)) else None)

        def chair_fn(tv_, named_, ent_):
            out, dbg = chair_step(tv_, texts, cue_texts, named_, ent_, legs, cp, room_present=room_present)
            chair_dbg.update(dbg)
            return out

    res = await asyncio.to_thread(name_hearing, tv, sig, ent, p, turn_ms, chair_fn)
    mixed = mixed_guard(tv, {int(i): w for i, w in wins.items()}, res, sig, ent, trim=p.trim) if guard else []
    for i, n, alt, nb, nw in mixed:
        log.info("  speaker_v2 mixed guard: turn %d unnamed (%s; %d/%d windows sound like %s)", i, n, nb, nw, alt)
    dropped = {i for i, *_ in mixed}
    blocked = locked | moved | nonsp | dropped
    intros = {s.idx: {**info, "hearing_id": str(hearing.id), "segment_idx": int(s.idx),
                      "start_ms": int(s.start_ms)}
              for s in turns if s.idx not in blocked and (info := intro_metadata(s.text or ""))}
    verify_mode = getattr(settings, "speaker_v2_auto_verify_mode", "shadow")
    receipts = {}
    conflicts.update(i for i, r in rows.items() if r.get("conflict"))
    conflicts.update(i for i, cs in cues.items() if i in llm_ok and
                         any(c["key"] != llm_ok[i]["identity"].key for c in cs))
    conflicts.update(i for i in intros if not any(c["cue_kind"] == "self_intro" for c in cues.get(i, [])))
    if guard and verify_mode in ("shadow", "live"):
        verification_conflicts = conflicts.copy()
        for s in turns:
            key = res.named.get(s.idx)
            if key and key.startswith("leg:"):
                name = ids[key].display_name if key in ids else lib_names.get(key, ("", None))[0]
                if addresses(s.text, name):
                    verification_conflicts.add(s.idx)
        receipts = await asyncio.to_thread(corroborate, tv, wins, res, ent, store.origins, cues, blocked, verification_conflicts)

    def ident(key: str) -> Identity:
        if key in ids:
            return ids[key]
        disp, lid = lib_names.get(key, (key.split(":", 1)[-1], None))
        return Identity(key, disp, lid)

    now = datetime.now(UTC)
    turn_rows = []
    promote = receipts if verify_mode == "live" and mode == "live" else {}
    for i in sorted(res.named.keys() | promote.keys()):
        if i in locked or i in moved or turn_ms.get(i, 0) < MIN_TURN_MS:  # belt and braces
            continue
        idn = ident(promote[i]["key"] if i in promote else res.named[i])
        sc = promote[i]["turn_score"] if i in promote else res.score.get(i)
        turn_rows.append({
            "hearing_id": hearing.id, "segment_idx": i, "identity_key": idn.key,
            "display_name": idn.display_name, "legislator_id": _uuid(idn.legislator_id),
            "method": res.how.get(i, "corroborated"), "score": None if sc is None else float(sc), "run_at": now,
        })
    vetted = {ext_identity(n).key for n in wit_names + known} | set(ent)
    renamed = assign_tiers(turn_rows, vetted, {int(s.idx): s.text for s in turns}, wit_names)
    for r in turn_rows:
        i = r["segment_idx"]
        if i in promote and r["identity_key"] == promote[i]["key"]:
            r.update(tier=AUTO, verification=promote[i])
    inherit_short(turns, turn_rows, tv, ent, blocked | conflicts, dropped, rows)
    turn_rows.sort(key=lambda r: r["segment_idx"])
    inherited = {r["segment_idx"] for r in turn_rows if r["method"] == "short-inherit"}
    # A single weak anchor is gated at lookup by library.entries_from.
    excluded = blocked | inherited | conflicts
    groups = anchor_groups(tv, {i: r for i, r in sig.items() if i not in excluded},
                           rules="weak", trim=p.trim, min_turns=1)
    lib_rows = []
    for key, (c, n) in groups.items():
        idn = ident(key)
        lib_rows.append({
            "identity_key": key, "display_name": idn.display_name, "legislator_id": _uuid(idn.legislator_id),
            "hearing_id": hearing.id, "centroid": [float(x) for x in c], "n_turns": int(n), "source": "anchor",
        })

    for r in lib_rows:
        if r["identity_key"] in renamed:
            r["identity_key"], r["display_name"] = renamed[r["identity_key"]].key, renamed[r["identity_key"]].display_name

    by_n: dict[str, int] = defaultdict(int)
    by_ms: dict[str, int] = defaultdict(int)
    auto_ms = 0
    for r in turn_rows:
        by_n[r["method"]] += 1
        by_ms[r["method"]] += turn_ms[r["segment_idx"]]
        if r["tier"] == AUTO:
            auto_ms += turn_ms[r["segment_idx"]]
    eligible = [i for i, ms in turn_ms.items() if ms >= MIN_TURN_MS and i not in locked and i not in nonsp]
    eligible_ms = sum(turn_ms[i] for i in eligible)
    stats = {
        "mode": mode,
        "dry_run": dry_run,
        "self_intros": list(intros.values()),
        "auto_verify": {"mode": verify_mode, "count": len(receipts), "receipts": receipts},
        "run_at": now.isoformat(),
        "turns": len(turns),
        "turns_eligible": len(eligible),
        "turns_embedded": len(tv),
        "human_locked": len(locked),
        "nonspeech_turns": len(nonsp),
        "nonspeech_minutes": round(sum(turn_ms[i] for i in nonsp) / 6e4, 1),
        "mixed_guard": guard,
        "mixed_dropped": len(mixed),
        "mixed_dropped_minutes": round(sum(turn_ms[i] for i, *_ in mixed) / 6e4, 1),
        "eligible_minutes": round(eligible_ms / 6e4, 1),
        "named_turns": dict(by_n),
        "named_minutes": {k: round(v / 6e4, 1) for k, v in by_ms.items()},
        "named_total_turns": len(turn_rows),
        "named_total_minutes": round(sum(by_ms.values()) / 6e4, 1),
        "auto_minutes": round(auto_ms / 6e4, 1),
        "propagation": p.prop,
        "chair": chair_dbg if chair_fn is not None else "off",
        "anchors": sum(1 for h in res.how.values() if h == "anchor"),
        "identities_named": len({r["identity_key"] for r in turn_rows}),
        "library_identities": len(ent),
        "library_rows_added": len(lib_rows),
        "witness_intros": {k: i.display_name for k, i in renamed.items()},
        "signals": {**regex_counts, **merge},
        "visual_ocr": ocr_res.stats if isinstance(ocr_res, VisualOCRResult) else {"mode": "off"},
        "llm": llm_stats,
    }
    stats["seconds"] = round(time.monotonic() - t0, 1)
    if turns_out is not None:
        turns_out.extend(turn_rows)
    if not dry_run:
        await store.replace_turns(hearing.id, [{k: v for k, v in r.items() if k not in ("tier", "verification")} for r in turn_rows])
        await store.replace_hearing_anchors(hearing.id, lib_rows)
        if mode == "live":
            from .live import apply_live
            stats["live"] = await apply_live(db, hearing.id, turn_rows, replace_v1=replace_v1, intros=intros)
            log.info("  speaker_v2 live: %s", stats["live"])
            if intros:
                from ...platform import upsert_hearing_people
                stats["people_db_upsert"] = await upsert_hearing_people(hearing, intros)
                log.info("  speaker_v2 people_db_upsert: %s", stats["people_db_upsert"])
        await db.execute(text(
            "UPDATE hearings SET post_processing_flags = "
            "COALESCE(post_processing_flags, '{}'::jsonb) || CAST(:flags AS jsonb) WHERE id=:id"
        ), {"id": hearing.id, "flags": json.dumps({FLAG_KEY: stats})})
    return stats
