"""Swipe review: one yes/no card at a time (cluster-review /swipe).

Tal, 2026-10-26: "give me just a really easy swipe left, swipe right type
review process." Every card is one decision on exactly one hearing, over the
segments it lists, and nothing else. Decks are filters over `review_cards`:

- auto_spot: a stable random sample of auto names from the chair step and the
  outside-speaker (witness) rules, one card per (hearing, person), so Tal can
  audit without reviewing everything.
- misheard: entity-review rows whose candidates are roster members that sound
  like the heard name (entity_correction.roster_sound_candidates), one card per
  candidate, best first.
- rename: Floor readers' rename proposals (specs/shared-speaker-corrections.md).
- entity: the rest of the entity-review queue (top candidate only), one card
  per (hearing, heard words, candidate) over every segment that says them,
  names that would change the public text first, most frequent first.

Verdicts (trust is the product):

- Confirm on a speaker card writes a manual (verified) label on the card's
  segments only, with the reviewer and time on the segment evidence and a
  review_card_events row. No speaker_confirmations row is written, so an undo
  leaves the hearing exactly as it was (segment repair reads those rows). A segment that already holds a human verdict (manual / mixed) is never
  touched. Nothing is enrolled into a voice profile, and speaker ID v2 neither
  names nor learns from manual segments, so a confirm feeds no voice library.
- Confirm on a text card rewrites the one token in that segment's text, keeps
  the raw ASR in text_corrections, and resolves the entity-review row.
- Reject records the verdict so the same proposal never comes back (the card's
  dedupe key is content based). On an auto name it also takes the name off the
  card's segments ('unknown', marked so a v2 re-run does not put it back).
  Otherwise the segments keep what they had.
- Undo puts back exactly what the verdict replaced (the card's `prior`), and
  refuses if anything else has changed those segments since.

Rename and entity verdicts are owner-only (settings.swipe_owner_emails_csv).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from .config import get_settings
from .entity_correction import (
    _TITLE_BEFORE_RE,
    _TITLED_RE,
    EXACT_ROSTER_RULE,
    KEEP_RULES,
    _is_person_candidate,
    clean_witness_text,
    exact_roster_member,
    hearing_name_words,
    keep_as_heard_rule,
)
from .models import (
    EntityReviewQueue,
    ExternalSpeaker,
    Hearing,
    HearingWitness,
    ReviewCard,
    ReviewCardEvent,
    SpeakerConfirmation,
    SpeakerProposal,
    TranscriptSegment,
)
from .speakers.evidence.injection import _normalize_name, _upsert_external_speaker
from .speakers.segment_repair import EVIDENCE_KEY as REPAIR_KEY
from .speakers.turns import rebuild_turns_for_hearing

log = logging.getLogger("media.swipe")

HUMAN_METHODS = ("manual", "mixed")
AUTO_METHOD = "speaker_v2"
BULK_SOURCE = "cluster_bulk"
SWIPE_KIND = "swipe"
REJECT_KIND = "swipe_reject"
EVENT_SOURCE = "swipe"


@dataclass(frozen=True)
class Deck:
    key: str
    label: str
    owner_only: bool


DECKS: dict[str, Deck] = {
    "auto_spot": Deck("auto_spot", "Spot-check auto names", False),
    "misheard": Deck("misheard", "Misheard member names", False),
    "rename": Deck("rename", "Reader renames", True),
    "entity": Deck("entity", "Spelling fixes", True),
}

CHAMBER_ROLE = {"S": "Senator", "H": "Representative", "senate": "Senator", "house": "Representative"}


class VerdictError(Exception):
    """A verdict or undo that cannot be applied as asked (shown to the reviewer)."""


def owner_emails() -> set[str]:
    return {e.strip().lower() for e in get_settings().swipe_owner_emails_csv.split(",") if e.strip()}


def may_decide(deck: str, email: str) -> bool:
    d = DECKS.get(deck)
    return d is not None and (not d.owner_only or email.lower() in owner_emails())


def _now() -> datetime:
    return datetime.now(UTC)


def _sample_key(*parts: Any) -> float:
    """A stable number in [0, 1) from the parts: the same input always lands the
    same way, so the spot-check sample never reshuffles between syncs."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) / float(16**12)


# ---------------------------------------------------------------------------
# Feeding the queue
# ---------------------------------------------------------------------------


def segment_print(seg: Any) -> str:
    """start_ms plus a short hash of the words as transcribed (before any
    spelling fix). A re-transcription rewrites segments in place under the same
    index; this is how a card or proposal sees that its line moved."""
    raw = (seg.text_corrections or {}).get("raw_text") or seg.text or ""
    return f"{int(seg.start_ms)}:{hashlib.sha1(' '.join(raw.split()).encode()).hexdigest()[:10]}"


def segment_prints(segs: Any) -> dict[str, str]:
    return {str(int(s.idx)): segment_print(s) for s in segs}


def prints_match(prints: dict | None, segs: dict[int, Any]) -> bool:
    """True when every fingerprinted segment is still the same line. Rows made
    before fingerprints existed (None) are not checked."""
    return all(int(i) in segs and segment_print(segs[int(i)]) == p for i, p in (prints or {}).items())


async def enqueue_card(db: AsyncSession, *, deck: str, kind: str, hearing_id: uuid.UUID,
                       segment_idxs: list[int], start_ms: int, end_ms: int, proposed_name: str,
                       source: str, dedupe_key: str, role: str | None = None,
                       evidence: str | None = None, legislator_id: uuid.UUID | str | None = None,
                       external_speaker_id: uuid.UUID | None = None, identity_key: str | None = None,
                       raw_token: str | None = None, replacement: str | None = None,
                       source_ref: str | None = None, sort_key: float = 0.0,
                       meta: dict | None = None) -> int | None:
    """Add one card. Returns its id, or None when a card with the same
    dedupe_key already exists (in any status, so a rejected one stays gone).
    A speaker card keeps its segments' fingerprints in meta["prints"]."""
    if deck not in DECKS:
        raise ValueError(f"unknown deck {deck!r}")
    if kind == "speaker" and "prints" not in (meta or {}):
        meta = {**(meta or {}), "prints": segment_prints((await db.execute(select(TranscriptSegment).where(
            TranscriptSegment.hearing_id == hearing_id,
            TranscriptSegment.idx.in_(sorted(set(segment_idxs)))))).scalars())}
    return (await db.execute(pg_insert(ReviewCard).values(
        deck=deck, kind=kind, hearing_id=hearing_id, segment_idxs=sorted(set(segment_idxs)),
        start_ms=int(start_ms), end_ms=int(end_ms), proposed_name=proposed_name, role=role,
        evidence=evidence, legislator_id=uuid.UUID(str(legislator_id)) if legislator_id else None,
        external_speaker_id=external_speaker_id, identity_key=identity_key, raw_token=raw_token,
        replacement=replacement, source=source, source_ref=source_ref, dedupe_key=dedupe_key,
        sort_key=sort_key, meta=meta,
    ).on_conflict_do_nothing(index_elements=[ReviewCard.dedupe_key]).returning(ReviewCard.id))).scalar()


async def _bulk_labels(db: AsyncSession, hearing_ids: set[uuid.UUID]) -> set[tuple[uuid.UUID, str]]:
    """(hearing, diarization label) pairs the 2026-06-02 cluster_bulk pass touched."""
    if not hearing_ids:
        return set()
    rows = await db.execute(select(SpeakerConfirmation.hearing_id, SpeakerConfirmation.diarization_label).where(
        SpeakerConfirmation.hearing_id.in_(hearing_ids),
        SpeakerConfirmation.detail["source"].astext == BULK_SOURCE))
    return {(h, lab) for h, lab in rows}


_INTRO_RE = re.compile(r"\b(?i:my name is|my name's)\s+((?:[A-Z][a-zA-Z.'\u2019-]+\s*){1,4})")


def _intro_quote(text: str | None) -> str | None:
    m = _INTRO_RE.search((text or "")[:300])
    if not m:
        return None
    return " ".join(m.group(0).split())[:60]


def _witness_row(name: str, rows: list[tuple[int, str, str]]) -> int | None:
    """1-based witness-list row whose name or raw text holds `name` (surname and
    first name), or None."""
    toks = [t for t in re.split(r"[\s.,]+", name.lower()) if len(t) > 1]
    if not toks:
        return None
    for pos, n, raw in rows:
        hay = f"{n} {raw}".lower()
        if toks[-1] in hay and (len(toks) == 1 or toks[0] in hay):
            return pos
    return None


async def sync_auto_spot(db: AsyncSession, rate: float | None = None) -> int:
    """Sample auto names from the chair step and the outside-speaker rules into
    the spot-check deck: one card per sampled (hearing, person), on that
    person's longest unbroken run of auto-named segments."""
    rate = get_settings().swipe_spot_rate if rate is None else rate
    ev = TranscriptSegment.evidence
    rows = (await db.execute(select(
        TranscriptSegment.hearing_id, TranscriptSegment.idx, TranscriptSegment.start_ms,
        TranscriptSegment.end_ms, TranscriptSegment.text, TranscriptSegment.diarization_label,
        TranscriptSegment.legislator_id, TranscriptSegment.external_speaker_id,
        ev["identity_key"].astext, ev["method"].astext,
    ).where(
        TranscriptSegment.source_method == AUTO_METHOD,
        or_(ev["method"].astext == "chair", TranscriptSegment.legislator_id.is_(None)),
    ).order_by(TranscriptSegment.hearing_id, TranscriptSegment.idx))).all()
    bulk = await _bulk_labels(db, {r[0] for r in rows})
    # longest run of consecutive segments per (hearing, identity, chair?)
    best: dict[tuple, list] = {}
    run: list = []

    def close(run_: list) -> None:
        if not run_:
            return
        h, key, chair = run_[0][0], run_[0][8], run_[0][9] == "chair"
        k = (h, key, chair)
        dur = sum(int(r[3]) - int(r[2]) for r in run_)
        if k not in best or dur > best[k][0]:
            best[k] = [dur, list(run_)]

    for r in rows:
        if run and (r[0] != run[-1][0] or r[8] != run[-1][8] or int(r[1]) != int(run[-1][1]) + 1
                    or (r[9] == "chair") != (run[-1][9] == "chair")):
            close(run)
            run = []
        run.append(r)
    close(run)

    picked = [(k, v[1]) for k, v in best.items() if k[1] and _sample_key("spot", k[0], k[1]) < rate]
    if not picked:
        return 0
    hearing_ids = {k[0] for k, _ in picked}
    wit: dict[uuid.UUID, list[tuple[int, str, str]]] = defaultdict(list)
    for h, n, raw in (await db.execute(select(
            HearingWitness.hearing_id, HearingWitness.name,
            HearingWitness.raw_text).where(HearingWitness.hearing_id.in_(hearing_ids))
            .order_by(HearingWitness.hearing_id, HearingWitness.agenda_position, HearingWitness.id))).all():
        wit[h].append((len(wit[h]) + 1, n or "", raw or ""))
    names = await _identity_names(db, {r[6] for _, run_ in picked for r in run_ if r[6]},
                                  {r[7] for _, run_ in picked for r in run_ if r[7]})
    added = 0
    for (h, key, chair), run_ in picked:
        if any((h, r[5]) in bulk for r in run_):
            continue
        first = run_[0]
        leg, ext = first[6], first[7]
        name, chamber = names.get(leg or ext, (None, None))
        if not name:
            continue
        text = " ".join((r[4] or "") for r in run_)
        if chair:
            role, evidence = "Chair", "presiding voice, named by the chair step"
        elif leg:
            role, evidence = CHAMBER_ROLE.get(chamber or "", "Member"), "auto name"
        else:
            quote = _intro_quote(text)
            row = _witness_row(name, wit.get(h, []))
            role = "Witness" if row else "Outside speaker"
            parts = [f'said "{quote}"'] if quote else []
            if row:
                parts.append(f"on witness list row {row}")
            if not parts:
                parts.append({"cluster": "voice matches this person in other hearings",
                              "ccen-lib": "voice matches this person in other hearings",
                              "weak-text": "named in the transcript"}.get(first[9] or "", "auto name"))
            evidence = "; ".join(parts)
        if await enqueue_card(
            db, deck="auto_spot", kind="speaker", hearing_id=h, segment_idxs=[int(r[1]) for r in run_],
            start_ms=int(first[2]), end_ms=int(run_[-1][3]), proposed_name=name, role=role,
            evidence=evidence, legislator_id=leg, external_speaker_id=ext, identity_key=key,
            source="v2_chair" if chair else "v2_outside",
            dedupe_key=f"spot:{h}:{key}:{'chair' if chair else 'name'}",
            sort_key=_sample_key("order", h, key), meta={"method": first[9]},
        ):
            added += 1
    return added


async def _identity_names(db: AsyncSession, leg_ids: set, ext_ids: set) -> dict:
    """id -> (display name, chamber) for legislators (platform) and externals."""
    from .platform import get_legislators_by_id

    out: dict = {}
    if leg_ids:
        try:
            by_id = await asyncio.wait_for(get_legislators_by_id(), 8.0)
        except Exception:
            log.warning("swipe: legislator names unavailable", exc_info=True)
            by_id = {}
        for lid in leg_ids:
            leg = by_id.get(str(lid)) or {}
            if (leg.get("full_name") or "").strip():
                out[lid] = (leg["full_name"].strip(), leg.get("chamber"))
    if ext_ids:
        for i, n in (await db.execute(select(ExternalSpeaker.id, ExternalSpeaker.display_name)
                                      .where(ExternalSpeaker.id.in_(ext_ids)))).all():
            if n and n.strip():
                out[i] = (n.strip(), None)
    return out


def _text_key(hearing_id: Any, seg_idx: int, token: str, candidate: str) -> str:
    return f"text:{hearing_id}:{seg_idx}:{token}:{candidate}"


def text_deck(candidates: list[dict] | None) -> str:
    return "misheard" if candidates and candidates[0].get("source") == "roster_sound" else "entity"


def _text_card_fields(row: Any, cand: dict, start_ms: int, end_ms: int) -> dict:
    src = cand.get("source")
    replacement = cand.get("text") or ""
    if src == "roster_sound":
        title = (replacement.split() or [""])[0]
        role = CHAMBER_ROLE.get({"senator": "S", "sen": "S", "sen.": "S"}.get(title.lower(), "H"))
        name = cand.get("name") or replacement
        evidence = f'heard "{row.raw_token}"; {name} is a {role.lower()} whose name sounds like it'
    else:
        role = {"legislator": "Member", "witness": "Witness list", "lexicon": "Agency or term"}.get(src or "")
        name = replacement
        evidence = f'heard "{row.raw_token}"; spelled like {replacement} ({src}, {cand.get("score")})'
    return dict(proposed_name=name, role=role, evidence=evidence, raw_token=row.raw_token,
                replacement=replacement, start_ms=int(start_ms), end_ms=int(end_ms))


def _group_key(hearing_id: Any, token: str, candidate: str, idxs: list[int]) -> str:
    digest = hashlib.sha1(",".join(map(str, sorted(idxs))).encode()).hexdigest()[:12]
    return f"textg:{hearing_id}:{token}:{candidate}:{digest}"


def entity_value_tier(row: Any, cand: dict, *, roster: list[dict], witness_names: list[str],
                      names: set[str]) -> int:
    """How much a spelling card matters, lowest first: 0 a titled name that would
    change a person's name in the public text, 1 another person's name, 2 an
    agency or term, 3 a rewrite a measured keep-as-heard rule says is wrong."""
    if keep_as_heard_rule(row.raw_token, row.context or "", row.candidates, roster=roster,
                          witness_names=witness_names, names=names) in KEEP_RULES:
        return 3
    if not _is_person_candidate(cand, witness_names):
        return 2
    ctx = row.context or ""
    at = ctx.find(row.raw_token)
    titled = bool(_TITLED_RE.match(row.raw_token.strip())) or (at > 0 and bool(_TITLE_BEFORE_RE.search(ctx[:at])))
    return 0 if titled else 1


async def _hearing_context(db: AsyncSession, hearing_ids: set) -> tuple[dict, dict]:
    """hearing -> jurisdiction roster, hearing -> cleaned witness names."""
    from .platform import get_legislators

    juris = dict((await db.execute(select(Hearing.id, Hearing.jurisdiction).where(
        Hearing.id.in_(hearing_ids)))).all()) if hearing_ids else {}
    by_state: dict[str, list[dict]] = {}
    rosters = {}
    for h in hearing_ids:
        j = (juris.get(h) or "AR").upper()
        if j not in by_state:
            by_state[j] = await get_legislators(j)
        rosters[h] = by_state[j]
    witnesses: dict = defaultdict(list)
    if hearing_ids:
        for h, n in (await db.execute(select(HearingWitness.hearing_id, HearingWitness.name).where(
                HearingWitness.hearing_id.in_(hearing_ids)))).all():
            if clean_witness_text(n or ""):
                witnesses[h].append(clean_witness_text(n))
    return rosters, witnesses


async def sync_text_decks(db: AsyncSession) -> int:
    """Cards for the pending entity-review rows.

    Misheard rows: one card per row, its first candidate that has no rejected
    card yet. Entity rows: one card per (hearing, heard words, top candidate)
    covering every segment that says them, ordered by value (entity_value_tier,
    then how often the same rewrite is queued across hearings). Pending entity
    cards that no longer match the queue (a re-run, a per-row legacy card) are
    marked stale; the rest get a fresh sort key."""
    rows = list((await db.execute(select(EntityReviewQueue).where(
        EntityReviewQueue.status == "pending").order_by(EntityReviewQueue.id))).scalars())
    have = {k: s for k, s in (await db.execute(select(ReviewCard.dedupe_key, ReviewCard.status).where(
        ReviewCard.kind == "text"))).all()}
    todo: list[tuple[str, dict, str, list[Any], float]] = []
    groups: dict[tuple, list[Any]] = defaultdict(list)
    for row in rows:
        deck = text_deck(row.candidates)
        cands = [c for c in (row.candidates or []) if c.get("text")]
        if deck == "entity":
            if cands:
                groups[(row.hearing_id, row.raw_token, cands[0]["text"])].append(row)
            continue
        for cand in [c for c in cands if c.get("source") == "roster_sound"]:
            key = _text_key(row.hearing_id, row.segment_idx, row.raw_token, cand["text"])
            st = have.get(key)
            if st == "rejected":
                continue  # offer the next candidate
            if st is None:
                todo.append(("misheard", cand, key, [row], float(row.id)))
                have[key] = "pending"
            break  # one live (or decided) card per row
    if groups:
        rosters, witnesses = await _hearing_context(db, {g[0] for g in groups})
        names = {h: hearing_name_words(rosters[h], witnesses.get(h, [])) for h in rosters}
        pair_freq: dict[tuple, int] = defaultdict(int)
        for (_, token, cand_text), grp in groups.items():
            pair_freq[(token, cand_text)] += len(grp)
    want: dict[str, float] = {}
    for (h, token, cand_text), grp in groups.items():
        cand = next(c for c in grp[0].candidates if c.get("text"))
        tier = entity_value_tier(grp[0], cand, roster=rosters[h], witness_names=witnesses.get(h, []),
                                 names=names[h])
        sort_key = tier * 1e6 - pair_freq[(token, cand_text)] * 1000 - len(grp)
        key = _group_key(h, token, cand_text, [r.segment_idx for r in grp])
        want[key] = sort_key
        if key not in have:
            todo.append(("entity", cand, key, grp, sort_key))
            have[key] = "pending"
    # Re-rank live entity cards; retire the ones the queue no longer backs, and
    # bring back a retired group the queue backs again.
    stale_ids = []
    for card in (await db.execute(select(ReviewCard).where(
            ReviewCard.deck == "entity", ReviewCard.kind == "text",
            or_(ReviewCard.status.in_(("pending", "skipped")),
                (ReviewCard.status == "stale") & ReviewCard.dedupe_key.in_(list(want) or [""]))))).scalars():
        if card.dedupe_key in want:
            card.sort_key = want[card.dedupe_key]
            if card.status == "stale":
                card.status = "pending"
        else:
            card.status = "stale"
            stale_ids.append(card.id)
    for cid in stale_ids:
        db.add(ReviewCardEvent(card_id=cid, action="stale", acted_by="system", detail={"reason": "regrouped"}))
    if not todo:
        return 0
    spans: dict[tuple, tuple[int, int]] = {}
    for h in {grp[0].hearing_id for *_, grp, _ in todo}:
        want_idx = [r.segment_idx for *_, grp, _ in todo for r in grp if r.hearing_id == h]
        for i, st, en in (await db.execute(select(TranscriptSegment.idx, TranscriptSegment.start_ms,
                                                  TranscriptSegment.end_ms).where(
                TranscriptSegment.hearing_id == h, TranscriptSegment.idx.in_(want_idx)))).all():
            spans[(h, int(i))] = (int(st), int(en))
    added = 0
    for deck, cand, key, grp, sort_key in todo:
        grp = sorted((r for r in grp if (r.hearing_id, r.segment_idx) in spans), key=lambda r: r.segment_idx)
        if not grp:
            continue
        first = spans[(grp[0].hearing_id, grp[0].segment_idx)]
        if await enqueue_card(db, deck=deck, kind="text", hearing_id=grp[0].hearing_id,
                              segment_idxs=[r.segment_idx for r in grp],
                              source="roster_sound" if deck == "misheard" else "entity",
                              source_ref=",".join(str(r.id) for r in grp), dedupe_key=key,
                              legislator_id=cand.get("id") if cand.get("source") in ("legislator", "roster_sound")
                              else None, sort_key=sort_key, **_text_card_fields(grp[0], cand, *first)):
            added += 1
    return added


_last_sync = 0.0
SYNC_EVERY_S = 300


async def sync_all(db: AsyncSession, force: bool = False) -> dict:
    """Refresh the machine-fed decks, at most every SYNC_EVERY_S per process."""
    global _last_sync
    if not force and time.monotonic() - _last_sync < SYNC_EVERY_S:
        return {}
    _last_sync = time.monotonic()
    out = {"auto_spot": await sync_auto_spot(db), "text": await sync_text_decks(db)}
    await db.flush()
    return out


# ---------------------------------------------------------------------------
# Reading cards
# ---------------------------------------------------------------------------


async def deck_counts(db: AsyncSession) -> dict[str, dict[str, int]]:
    out = {d: {"pending": 0, "skipped": 0, "done": 0} for d in DECKS}
    for deck, st, n in (await db.execute(select(ReviewCard.deck, ReviewCard.status, func.count())
                                         .group_by(ReviewCard.deck, ReviewCard.status))).all():
        if st in ("pending", "skipped"):
            out[deck][st] += n
        elif st in ("confirmed", "rejected"):
            out[deck]["done"] += n
    return out


def _media(h: Hearing) -> dict | None:
    def bunny(u: str | None, exts: tuple[str, ...]) -> bool:
        return bool(u) and ".b-cdn.net/" in u and u.lower().endswith(exts)

    if bunny(h.audio_url, (".mp3", ".mp4")):
        audio = h.audio_url
    elif bunny(h.video_url, (".mp4",)):
        audio = h.video_url
    else:
        audio = None
    video = h.video_url if bunny(h.video_url, (".mp4",)) else None
    if not audio and not video:
        return None
    return {"audio_url": audio, "video_url": video}


async def _current_names(db: AsyncSession, segs: list[Any]) -> dict[int, str | None]:
    names = await _identity_names(db, {s.legislator_id for s in segs if s.legislator_id},
                                  {s.external_speaker_id for s in segs if s.external_speaker_id})
    out = {}
    for s in segs:
        n = names.get(s.legislator_id or s.external_speaker_id, (None,))[0]
        if s.source_method == "manual":
            out[int(s.idx)] = f"{n} (verified)" if n else None
        elif s.source_method == AUTO_METHOD:
            out[int(s.idx)] = f"{n} (auto)" if n else None
        else:
            out[int(s.idx)] = None
    return out


def _card_is_live(card: ReviewCard, segs: dict[int, Any]) -> bool:
    """False when the transcript moved on since the card was made."""
    if any(i not in segs for i in card.segment_idxs):
        return False
    if not prints_match((card.meta or {}).get("prints"), segs):
        return False
    if card.kind == "text":
        return all((card.raw_token or "") in (segs[i].text or "") for i in card.segment_idxs)
    if card.deck == "auto_spot":
        return all(segs[i].source_method == AUTO_METHOD
                   and (segs[i].evidence or {}).get("identity_key") == card.identity_key
                   for i in card.segment_idxs)
    return True


async def next_cards(db: AsyncSession, deck: str, limit: int = 4, exclude: list[int] | None = None) -> list[dict]:
    """The next pending cards of a deck, ready to render. Cards whose segments
    changed since they were made are marked stale and skipped."""
    out: list[dict] = []
    seen = set(exclude or [])
    for _ in range(5):
        q = select(ReviewCard).where(ReviewCard.deck == deck, ReviewCard.status == "pending")
        if seen:
            q = q.where(ReviewCard.id.notin_(seen))
        cards = list((await db.execute(q.order_by(ReviewCard.sort_key, ReviewCard.id)
                                       .limit(limit - len(out)))).scalars())
        if not cards:
            break
        seen |= {c.id for c in cards}
        out += await render_cards(db, cards)
        if len(out) >= limit:
            break
    return out[:limit]


async def render_cards(db: AsyncSession, cards: list[ReviewCard]) -> list[dict]:
    hearings = {h.id: h for h in (await db.execute(select(Hearing).where(
        Hearing.id.in_({c.hearing_id for c in cards})))).scalars()}
    want = defaultdict(set)
    for c in cards:
        want[c.hearing_id] |= set(c.segment_idxs)
    segs: dict[uuid.UUID, dict[int, Any]] = defaultdict(dict)
    for h, idxs in want.items():
        for s in (await db.execute(select(TranscriptSegment).where(
                TranscriptSegment.hearing_id == h, TranscriptSegment.idx.in_(idxs)))).scalars():
            segs[h][int(s.idx)] = s
    rename_counts = await _proposal_counts(db, [c.id for c in cards if c.deck == "rename"])
    open_rows = await _open_entity_rows(db, [c for c in cards if c.kind == "text"])
    out = []
    for c in cards:
        hs = segs.get(c.hearing_id, {})
        h = hearings.get(c.hearing_id)
        settled = c.kind == "text" and any((c.hearing_id, i, c.raw_token) not in open_rows for i in c.segment_idxs)
        if h is None or settled or not _card_is_live(c, hs):
            c.status = "stale"
            db.add(ReviewCardEvent(card_id=c.id, action="stale", acted_by="system"))
            await _settle_proposals(db, c, _now())
            continue
        mine = [hs[i] for i in c.segment_idxs]
        current = await _current_names(db, mine[:1]) if c.kind == "speaker" else {}
        # A text card shows its first segment; the rest say the same words.
        text = " ".join((s.text or "").strip() for s in (mine[:1] if c.kind == "text" else mine))
        evidence = c.evidence
        if c.deck == "rename":
            n = rename_counts.get(c.id, 0)
            evidence = "; ".join(p for p in (f"{n} reader{'s' if n != 1 else ''} suggested this", evidence) if p)
        out.append({
            "id": c.id, "deck": c.deck, "kind": c.kind,
            "decision": _decision(c), "name": c.proposed_name, "role": c.role,
            "evidence": evidence, "raw_token": c.raw_token, "replacement": c.replacement,
            "text": text[:1200], "segments": len(c.segment_idxs),
            "current": next(iter(current.values()), None) if current else None,
            "start_s": round(c.start_ms / 1000, 2), "end_s": round(c.end_ms / 1000, 2),
            "hearing": {"id": str(h.id), "title": h.title, "date": h.date.isoformat() if h.date else None},
            "media": _media(h),
        })
    await db.flush()
    return out


async def _open_entity_rows(db: AsyncSession, cards: list[ReviewCard]) -> set[tuple]:
    """(hearing, segment, token) of the entity-review rows still pending for these
    text cards. A row settled elsewhere (say the exact-roster auto-clear) makes
    its card stale."""
    if not cards:
        return set()
    rows = await db.execute(select(EntityReviewQueue.hearing_id, EntityReviewQueue.segment_idx,
                                   EntityReviewQueue.raw_token).where(
        EntityReviewQueue.status == "pending",
        EntityReviewQueue.hearing_id.in_({c.hearing_id for c in cards}),
        EntityReviewQueue.raw_token.in_({c.raw_token for c in cards})))
    return {(h, int(i), t) for h, i, t in rows.all()}


def _all_rows_open(card: ReviewCard, open_rows: set[tuple]) -> bool:
    return all((card.hearing_id, i, card.raw_token) in open_rows for i in card.segment_idxs)


def _decision(c: ReviewCard) -> str:
    if c.kind == "text":
        return "Spelling fix" if c.deck == "entity" else "Misheard member name"
    if c.deck == "auto_spot":
        return "Is this auto name right?"
    if (c.meta or {}).get("dispute"):
        return "Dispute on a verified name"
    if (c.meta or {}).get("not_this_person"):
        return "Reader says this is not the named person"
    return "Reader rename"


async def _proposal_counts(db: AsyncSession, card_ids: list[int]) -> dict[int, int]:
    if not card_ids:
        return {}
    rows = await db.execute(select(SpeakerProposal.card_id, func.count(func.distinct(SpeakerProposal.proposer)))
                            .where(SpeakerProposal.card_id.in_(card_ids),
                                   SpeakerProposal.status.in_(("pending", "accepted")))
                            .group_by(SpeakerProposal.card_id))
    return {c: n for c, n in rows.all()}


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


def _snap(s: Any) -> dict:
    return {"idx": int(s.idx), "source_method": s.source_method,
            "legislator_id": str(s.legislator_id) if s.legislator_id else None,
            "external_speaker_id": str(s.external_speaker_id) if s.external_speaker_id else None,
            "confidence": s.confidence, "evidence": s.evidence, "text": s.text,
            "text_corrections": s.text_corrections}


def _keep_repair(old: dict | None, new: dict) -> dict:
    if isinstance(old, dict) and REPAIR_KEY in old:
        new[REPAIR_KEY] = old[REPAIR_KEY]
    return new


async def _segments(db: AsyncSession, card: ReviewCard) -> list[TranscriptSegment]:
    return list((await db.execute(select(TranscriptSegment).where(
        TranscriptSegment.hearing_id == card.hearing_id, TranscriptSegment.idx.in_(card.segment_idxs))
        .order_by(TranscriptSegment.idx).with_for_update())).scalars())


async def apply_verdict(db: AsyncSession, card_id: int, verdict: str, by: str) -> ReviewCard:
    if verdict not in ("confirm", "reject", "skip"):
        raise VerdictError("verdict must be confirm, reject or skip")
    card = (await db.execute(select(ReviewCard).where(ReviewCard.id == card_id).with_for_update())).scalar_one_or_none()
    if card is None:
        raise VerdictError("no such card")
    if not may_decide(card.deck, by):
        raise PermissionError("only the deck owner can decide these cards")
    if card.status != "pending":
        raise VerdictError(f"card is already {card.status}")
    now = _now()
    detail: dict = {"deck": card.deck}
    if verdict == "skip":
        card.status = "skipped"
    else:
        segs = await _segments(db, card)
        if not _card_is_live(card, {int(s.idx): s for s in segs}) or (
                card.kind == "text" and not _all_rows_open(card, await _open_entity_rows(db, [card]))):
            card.status = "stale"
            db.add(ReviewCardEvent(card_id=card.id, action="stale", acted_by=by))
            await _settle_proposals(db, card, now)
            await db.flush()
            raise VerdictError("the transcript changed since this card was made; it was removed")
        if card.kind == "text":
            detail |= await _text_verdict(db, card, segs, verdict, by, now)
        else:
            detail |= await _speaker_verdict(db, card, segs, verdict, by, now)
        card.status = "confirmed" if verdict == "confirm" else "rejected"
    card.verdict_by, card.verdict_at = by, now
    db.add(ReviewCardEvent(card_id=card.id, action=verdict, acted_by=by, detail=detail))
    await _settle_proposals(db, card, now)
    await db.flush()
    return card


async def _speaker_verdict(db: AsyncSession, card: ReviewCard, segs: list[TranscriptSegment], verdict: str,
                           by: str, now: datetime) -> dict:
    bulk = await _bulk_labels(db, {card.hearing_id})
    open_segs = [s for s in segs if s.source_method not in HUMAN_METHODS
                 and (card.hearing_id, s.diarization_label) not in bulk]
    not_this = bool((card.meta or {}).get("not_this_person"))
    if verdict == "reject" and card.deck != "auto_spot":
        # A rejected reader proposal changes nothing on the transcript.
        card.prior = {"segments": []}
        return {"changed": 0}
    if verdict == "confirm" and card.deck == "rename" and not not_this and not open_segs:
        raise VerdictError("every turn here already has a verified name; swipe does not change one (reject or skip)")
    leg, ext = card.legislator_id, card.external_speaker_id
    if verdict == "confirm" and not not_this and leg is None and ext is None:
        ext = await _upsert_external_speaker(db, card.proposed_name, created_by=f"swipe:{by}"[:128])
        card.external_speaker_id = ext
    unname = verdict == "reject" or not_this
    card.prior = {"segments": [_snap(s) for s in open_segs]}
    stamp = {"card_id": card.id, "by": by, "at": now.isoformat()}
    for s in open_segs:
        if unname:
            rejected = (s.evidence or {}).get("identity_key") if s.source_method == AUTO_METHOD else None
            s.legislator_id, s.external_speaker_id = None, None
            s.source_method = "unknown"
            s.evidence = _keep_repair(s.evidence, {"kind": REJECT_KIND, "identity_key": rejected or card.identity_key,
                                                   **stamp})
        else:
            s.legislator_id, s.external_speaker_id = (leg, None) if leg else (None, ext)
            s.source_method = "manual"
            s.evidence = _keep_repair(s.evidence, {"kind": SWIPE_KIND, "deck": card.deck, **stamp})
    if open_segs:
        await db.flush()
        await rebuild_turns_for_hearing(db, card.hearing_id)
    return {"changed": len(open_segs), "left_alone": len(segs) - len(open_segs)}


def _replace_once(text: str, token: str, replacement: str) -> str:
    i = text.find(token)
    return text if i < 0 else text[:i] + replacement + text[i + len(token):]


async def _text_verdict(db: AsyncSession, card: ReviewCard, segs: list[TranscriptSegment], verdict: str,
                        by: str, now: datetime) -> dict:
    """A text verdict covers every segment on the card, in its one hearing."""
    seg = segs[0]
    rows = list((await db.execute(select(EntityReviewQueue).where(
        EntityReviewQueue.hearing_id == card.hearing_id, EntityReviewQueue.segment_idx.in_(card.segment_idxs),
        EntityReviewQueue.raw_token == card.raw_token, EntityReviewQueue.status == "pending")
        .with_for_update())).scalars())
    prior = {"segments": [_snap(s) for s in segs] if verdict == "confirm" else [],
             "entity_rows": [r.id for r in rows], "next_card": None}
    if verdict == "confirm":
        card.prior = prior
        for s in segs:
            corr = dict(s.text_corrections or {})
            corr.setdefault("raw_text", s.text)
            new_text = _replace_once(s.text, card.raw_token, card.replacement)
            corr["corrected_text"] = new_text
            corr["status"] = "corrected"
            corr["corrections"] = [*corr.get("corrections", []), {
                "token": card.raw_token, "replacement": card.replacement, "source": EVENT_SOURCE,
                "human": True, "card_id": card.id, "by": by, "at": now.isoformat()}]
            s.text, s.text_corrections = new_text, corr
        for r in rows:
            r.status, r.resolved_replacement, r.resolved_by, r.resolved_at = "resolved", card.replacement, by, now
        await db.flush()
        await rebuild_turns_for_hearing(db, card.hearing_id)
        return {"text": True}
    # reject: offer the next roster candidate on a misheard row, else close the row
    nxt = None
    if card.deck == "misheard" and len(card.segment_idxs) == 1 and rows:
        cands = [c for c in (rows[0].candidates or []) if c.get("source") == "roster_sound" and c.get("text")]
        texts = [c["text"] for c in cands]
        if card.replacement in texts and texts.index(card.replacement) + 1 < len(cands):
            cand = cands[texts.index(card.replacement) + 1]
            nxt = await enqueue_card(
                db, deck="misheard", kind="text", hearing_id=card.hearing_id, segment_idxs=[int(seg.idx)],
                source="roster_sound", source_ref=str(rows[0].id), sort_key=card.sort_key,
                dedupe_key=_text_key(card.hearing_id, seg.idx, card.raw_token, cand["text"]),
                legislator_id=cand.get("id"), **_text_card_fields(rows[0], cand, seg.start_ms, seg.end_ms))
    if nxt is None:
        for r in rows:
            r.status, r.resolved_by, r.resolved_at = "skipped", by, now
    # Assigned whole, after the insert above: an in-place change to a JSONB dict
    # after an autoflush would never be saved.
    card.prior = {**prior, "next_card": nxt}
    return {"next_card": nxt}


async def undo_last(db: AsyncSession, by: str) -> ReviewCard:
    """Reverse this reviewer's most recent verdict that is still in force."""
    card = (await db.execute(select(ReviewCard).where(
        ReviewCard.verdict_by == by, ReviewCard.status.in_(("confirmed", "rejected", "skipped")))
        .order_by(ReviewCard.verdict_at.desc(), ReviewCard.id.desc()).limit(1).with_for_update())).scalar_one_or_none()
    if card is None:
        raise VerdictError("nothing to undo")
    prior = card.prior or {}
    detail: dict = {"from": card.status}
    if card.status != "skipped":
        if card.kind == "speaker":
            detail |= await _undo_speaker(db, card, prior)
        else:
            detail |= await _undo_text(db, card, prior)
    card.status, card.verdict_by, card.verdict_at, card.prior = "pending", None, None, None
    db.add(ReviewCardEvent(card_id=card.id, action="undo", acted_by=by, detail=detail))
    await _settle_proposals(db, card, _now())
    await db.flush()
    return card


async def _undo_speaker(db: AsyncSession, card: ReviewCard, prior: dict) -> dict:
    snaps = prior.get("segments") or []
    if not snaps:
        return {"changed": 0}
    segs = {int(s.idx): s for s in (await db.execute(select(TranscriptSegment).where(
        TranscriptSegment.hearing_id == card.hearing_id,
        TranscriptSegment.idx.in_([p["idx"] for p in snaps])).with_for_update())).scalars()}
    for p in snaps:
        s = segs.get(p["idx"])
        if s is None or (s.evidence or {}).get("card_id") != card.id:
            raise VerdictError("those turns changed after this verdict; undo refused")
    for p in snaps:
        s = segs[p["idx"]]
        s.source_method = p["source_method"]
        s.legislator_id = uuid.UUID(p["legislator_id"]) if p["legislator_id"] else None
        s.external_speaker_id = uuid.UUID(p["external_speaker_id"]) if p["external_speaker_id"] else None
        s.confidence, s.evidence = p["confidence"], p["evidence"]
    await db.flush()
    await rebuild_turns_for_hearing(db, card.hearing_id)
    return {"changed": len(snaps)}


async def _undo_text(db: AsyncSession, card: ReviewCard, prior: dict) -> dict:
    snaps = prior.get("segments") or []
    for p in snaps:
        s = (await db.execute(select(TranscriptSegment).where(
            TranscriptSegment.hearing_id == card.hearing_id, TranscriptSegment.idx == p["idx"])
            .with_for_update())).scalar_one_or_none()
        last = ((s.text_corrections or {}).get("corrections") or [{}])[-1] if s is not None else {}
        if s is None or last.get("card_id") != card.id:
            raise VerdictError("that text changed after this verdict; undo refused")
        s.text, s.text_corrections = p["text"], p["text_corrections"]
    rows = prior.get("entity_rows") or []
    if rows:
        await db.execute(update(EntityReviewQueue).where(EntityReviewQueue.id.in_(rows)).values(
            status="pending", resolved_replacement=None, resolved_by=None, resolved_at=None))
    nxt = prior.get("next_card")
    if nxt:
        # The follow-on candidate goes away with the rejection that made it, unless decided.
        await db.execute(delete(ReviewCard).where(ReviewCard.id == nxt, ReviewCard.status == "pending"))
    if snaps:
        await db.flush()
        await rebuild_turns_for_hearing(db, card.hearing_id)
    return {"text": bool(snaps), "entity_rows": len(rows)}


# ---------------------------------------------------------------------------
# Reader proposals (The Floor -> core; shared-speaker-corrections spec)
# ---------------------------------------------------------------------------

PROPOSALS_PER_DAY = 50
HEARINGS_PER_DAY = 10
PAUSE_REJECTED = 3   # of the last PAUSE_WINDOW decided proposals
PAUSE_WINDOW = 5


class ProposalLimit(Exception):  # noqa: N818 - a refusal the caller shows as a message
    pass


async def _resolve_proposal_identity(db: AsyncSession, hearing: Hearing, name: str,
                                     legislator_id: uuid.UUID | None) -> dict:
    """Who a typed name points at: a roster member, a witness-list person, an
    outside speaker the core knows, or a new outside name."""
    from .platform import get_legislators

    roster = await get_legislators(hearing.jurisdiction or "AR")
    if legislator_id is not None:
        leg = next((x for x in roster if str(x.get("id")) == str(legislator_id)), None)
        if leg is None:
            raise ValueError("legislator_id is not on this hearing's roster")
        return {"legislator_id": leg["id"], "name": leg["full_name"],
                "role": CHAMBER_ROLE.get(leg.get("chamber") or "", "Member"), "evidence": "picked from the roster",
                "key": f"leg:{leg['id']}"}
    want = _normalize_name(re.sub(r"^(senator|sen\.?|representative|rep\.?)\s+", "", name, flags=re.I))
    hits = [x for x in roster if _normalize_name(x.get("full_name") or "") == want]
    if len({x["id"] for x in hits}) == 1:
        leg = hits[0]
        return {"legislator_id": leg["id"], "name": leg["full_name"],
                "role": CHAMBER_ROLE.get(leg.get("chamber") or "", "Member"), "evidence": "matches the roster",
                "key": f"leg:{leg['id']}"}
    wit = [(i + 1, n or "", raw or "") for i, (n, raw) in enumerate((await db.execute(select(
        HearingWitness.name, HearingWitness.raw_text).where(HearingWitness.hearing_id == hearing.id)
        .order_by(HearingWitness.agenda_position, HearingWitness.id))).all())]
    row = _witness_row(name, wit)
    ext = (await db.execute(select(ExternalSpeaker.id).where(
        ExternalSpeaker.display_name_normalized == _normalize_name(name)))).scalar_one_or_none()
    if row:
        ev = f"on witness list row {row}"
    elif ext:
        ev = "a known outside speaker"
    else:
        ev = "new outside name: check the spelling"
    return {"external_speaker_id": ext, "name": " ".join(name.split()), "role": "Witness" if row else "Outside speaker",
            "evidence": ev, "key": f"ext:{_normalize_name(name)}"}


MAX_PROPOSAL_SEGMENTS = 200
PLAY_MAX_MS = 90_000


async def create_proposal(db: AsyncSession, *, proposer: str, proposer_org: str | None, hearing_id: uuid.UUID,
                          scope: str, name: str | None, legislator_id: uuid.UUID | None,
                          segment: int | None = None, segments: list[int] | None = None,
                          proposer_issuer: str | None = None, not_this_person: bool = False) -> SpeakerProposal:
    """One reader proposal over one or more segments of one hearing: one
    proposal against the daily limits, one card, one verdict for all of them."""
    if scope not in ("segment", "speaker"):
        raise ValueError("scope must be segment or speaker")
    asked = sorted({int(i) for i in (segments if segments else [] if segment is None else [segment])})
    if not asked:
        raise ValueError("segments is required")
    if len(asked) > MAX_PROPOSAL_SEGMENTS:
        raise ValueError(f"at most {MAX_PROPOSAL_SEGMENTS} segments per proposal")
    name = " ".join((name or "").split())
    if not not_this_person and not 1 <= len(name) <= 80:
        raise ValueError("name must be 1 to 80 characters")
    hearing = await db.get(Hearing, hearing_id)
    if hearing is None:
        raise LookupError("hearing not found")
    picked = list((await db.execute(select(TranscriptSegment).where(
        TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.idx.in_(asked))
        .order_by(TranscriptSegment.idx))).scalars())
    if len(picked) != len(asked):
        raise ValueError("segment out of range")
    seg = picked[0]
    mine = (SpeakerProposal.proposer == proposer,
            SpeakerProposal.proposer_issuer.is_not_distinct_from(proposer_issuer))
    since = _now() - timedelta(days=1)
    recent = (await db.execute(select(func.count(), func.count(func.distinct(SpeakerProposal.hearing_id))).where(
        *mine, SpeakerProposal.created_at >= since))).one()
    new_hearing = not (await db.execute(select(SpeakerProposal.id).where(
        *mine, SpeakerProposal.created_at >= since,
        SpeakerProposal.hearing_id == hearing_id).limit(1))).first()
    if recent[0] >= PROPOSALS_PER_DAY or (new_hearing and recent[1] >= HEARINGS_PER_DAY):
        raise ProposalLimit("rate_limited")
    labels = {s.diarization_label for s in picked if s.diarization_label}
    if scope == "speaker" and labels:
        idxs = sorted(set(asked) | set((await db.execute(select(TranscriptSegment.idx).where(
            TranscriptSegment.hearing_id == hearing_id,
            TranscriptSegment.diarization_label.in_(labels)))).scalars()))
    else:
        idxs = asked
    decided = list((await db.execute(select(SpeakerProposal.status).where(
        *mine, SpeakerProposal.status.in_(("accepted", "rejected")))
        .order_by(SpeakerProposal.decided_at.desc()).limit(PAUSE_WINDOW))).scalars())
    paused = sum(s == "rejected" for s in decided) >= PAUSE_REJECTED
    segs = list((await db.execute(select(TranscriptSegment).where(
        TranscriptSegment.hearing_id == hearing_id, TranscriptSegment.idx.in_(idxs))
        .order_by(TranscriptSegment.idx))).scalars())
    prints = segment_prints(segs)
    prop = SpeakerProposal(id=uuid.uuid4(), proposer=proposer, proposer_issuer=proposer_issuer,
                           proposer_org=proposer_org, hearing_id=hearing_id,
                           segment_idxs=idxs, segment_prints=prints, scope=scope, name=name or None,
                           legislator_id=legislator_id, not_this_person=not_this_person,
                           status="paused" if paused else "pending")
    db.add(prop)
    if paused:
        await db.flush()
        return prop
    if not_this_person:
        current = await _current_names(db, [seg])
        who = next(iter(current.values()), None)
        ident = {"name": f"Not {who.rsplit(' (', 1)[0]}" if who else "Not this person", "role": "Not this person",
                 "evidence": f"public name now: {who}" if who else "no public name now",
                 "key": "not:" + ((seg.evidence or {}).get("identity_key") or str(seg.legislator_id or
                                                                                 seg.external_speaker_id))}
    else:
        ident = await _resolve_proposal_identity(db, hearing, name, legislator_id)
    verified = sum(s.source_method in HUMAN_METHODS for s in segs)
    evidence = ident["evidence"] + (f"; {verified} of {len(segs)} turns already verified, left alone"
                                    if verified else "")
    # The fingerprints are in the key: after a re-transcription the same
    # indexes are different lines, so they get a new card, not the stale one.
    lines = hashlib.sha1(json.dumps(prints, sort_keys=True).encode()).hexdigest()[:10]
    key = f"rename:{hearing_id}:{','.join(map(str, sorted(idxs)))}:{ident['key']}:{lines}"
    card_id = await enqueue_card(
        db, deck="rename", kind="speaker", hearing_id=hearing_id, segment_idxs=idxs,
        start_ms=int(seg.start_ms), end_ms=min(int(picked[-1].end_ms), int(seg.start_ms) + PLAY_MAX_MS),
        proposed_name=ident["name"], role=ident["role"],
        evidence=evidence, legislator_id=ident.get("legislator_id"),
        external_speaker_id=ident.get("external_speaker_id"), identity_key=ident["key"],
        source="floor_rename", dedupe_key=key,
        meta={"not_this_person": not_this_person, "scope": scope, "dispute": verified == len(segs),
              "prints": prints})
    card = (await db.execute(select(ReviewCard).where(ReviewCard.dedupe_key == key))).scalar_one()
    prop.card_id = card.id if card_id is None else card_id
    if card.status == "confirmed":
        prop.status, prop.decided_at = "accepted", card.verdict_at
    elif card.status == "rejected":
        prop.status, prop.decided_at = "rejected", card.verdict_at
    elif card.status == "stale":
        prop.status, prop.decided_at = "stale", _now()
    elif card.status == "withdrawn":
        card.status = "pending"
    if card_id is None and card.status == "pending":
        # A second reader agreeing moves the card up the deck.
        card.sort_key = card.sort_key - 1.0
    await db.flush()
    return prop


async def withdraw_proposal(db: AsyncSession, proposer: str, proposal_id: uuid.UUID,
                            proposer_issuer: str | None = None) -> bool:
    prop = await db.get(SpeakerProposal, proposal_id)
    if prop is None or prop.proposer != proposer or prop.proposer_issuer != proposer_issuer:
        return False
    if prop.status not in ("pending", "paused"):
        raise VerdictError(f"proposal is already {prop.status}")
    prop.status, prop.decided_at = "withdrawn", _now()
    if prop.card_id:
        others = (await db.execute(select(func.count()).where(
            SpeakerProposal.card_id == prop.card_id, SpeakerProposal.id != prop.id,
            SpeakerProposal.status == "pending"))).scalar_one()
        if not others:
            await db.execute(update(ReviewCard).where(ReviewCard.id == prop.card_id,
                                                      ReviewCard.status == "pending").values(status="withdrawn"))
    await db.flush()
    return True


async def _settle_proposals(db: AsyncSession, card: ReviewCard, now: datetime) -> None:
    if card.deck != "rename":
        return
    if card.status in ("confirmed", "rejected"):
        await db.execute(update(SpeakerProposal).where(
            SpeakerProposal.card_id == card.id, SpeakerProposal.status == "pending").values(
            status="accepted" if card.status == "confirmed" else "rejected", decided_at=now))
    elif card.status == "stale":
        # The lines moved under it (a re-transcription): never applied.
        await db.execute(update(SpeakerProposal).where(
            SpeakerProposal.card_id == card.id, SpeakerProposal.status == "pending").values(
            status="stale", decided_at=now))
    elif card.status == "pending":
        await db.execute(update(SpeakerProposal).where(
            SpeakerProposal.card_id == card.id, SpeakerProposal.status.in_(("accepted", "rejected"))).values(
            status="pending", decided_at=None))


# ---------------------------------------------------------------------------
# Entity queue auto-clear: rows a measured, GO'd rule says to keep as heard
# (entity_correction.keep_as_heard_rule). Resolved with no text change, the
# rule recorded on the row (resolved_by "auto:<rule>"), reversible per rule.
# ---------------------------------------------------------------------------

AUTOCLEAR_RULE = EXACT_ROSTER_RULE
AUTOCLEAR_RULES = (EXACT_ROSTER_RULE, *KEEP_RULES)


async def autoclear_entity(db: AsyncSession, apply: bool = False, rule: str = EXACT_ROSTER_RULE) -> dict:
    """Resolve, with no text change, the pending entity rows `rule` matches, and
    retire their open cards. Dry run unless apply. The sample is 30 random
    matches, the same 30 for the same queue."""
    if rule not in AUTOCLEAR_RULES:
        raise ValueError(f"unknown rule {rule!r}")
    rows = list((await db.execute(select(EntityReviewQueue).where(
        EntityReviewQueue.status == "pending").order_by(EntityReviewQueue.id))).scalars())
    rosters, witnesses = await _hearing_context(db, {r.hearing_id for r in rows})
    names = {h: hearing_name_words(rosters[h], witnesses.get(h, [])) for h in rosters}
    hits = [r for r in rows if keep_as_heard_rule(
        r.raw_token, r.context or "", r.candidates, roster=rosters[r.hearing_id],
        witness_names=witnesses.get(r.hearing_id, []), names=names[r.hearing_id]) == rule]
    out: dict = {"rule": rule, "pending": len(rows), "cleared" if apply else "would_clear": len(hits),
                 "hearings": len({r.hearing_id for r in hits})}
    if apply and hits:
        now, by = _now(), f"auto:{rule}"
        for r in hits:
            r.status, r.resolved_replacement, r.resolved_by, r.resolved_at = "resolved", r.raw_token, by, now
        cleared = {(r.hearing_id, r.segment_idx, r.raw_token) for r in hits}
        staled = 0
        for card in (await db.execute(select(ReviewCard).where(
                ReviewCard.kind == "text", ReviewCard.status.in_(("pending", "skipped")),
                ReviewCard.hearing_id.in_({r.hearing_id for r in hits})))).scalars():
            if any((card.hearing_id, i, card.raw_token) in cleared for i in card.segment_idxs):
                db.add(ReviewCardEvent(card_id=card.id, action="stale", acted_by=by,
                                       detail={"reason": rule, "from": card.status}))
                card.status = "stale"
                staled += 1
        out["cards_retired"] = staled
        await db.flush()
    pick = random.Random(rule).sample(hits, min(30, len(hits)))
    out["sample"] = [{"id": r.id, "token": r.raw_token, "queued": ((r.candidates or [{}])[0]).get("text"),
                      "context": " ".join((r.context or "").split())[:110]} for r in pick]
    return out


async def revert_autoclear(db: AsyncSession, rule: str) -> dict:
    """Undo `autoclear_entity(rule, apply=True)`: its rows go back to pending and
    the cards it retired go back to where they were."""
    by = f"auto:{rule}"
    rows = (await db.execute(update(EntityReviewQueue).where(
        EntityReviewQueue.resolved_by == by, EntityReviewQueue.status == "resolved").values(
        status="pending", resolved_replacement=None, resolved_by=None, resolved_at=None)
        .returning(EntityReviewQueue.id))).scalars().all()
    events = (await db.execute(select(ReviewCardEvent).where(
        ReviewCardEvent.action == "stale", ReviewCardEvent.acted_by == by))).scalars().all()
    restored = 0
    for ev in events:
        card = await db.get(ReviewCard, ev.card_id)
        if card is not None and card.status == "stale":
            card.status = (ev.detail or {}).get("from") or "pending"
            db.add(ReviewCardEvent(card_id=card.id, action="unstale", acted_by=by))
            restored += 1
    await db.flush()
    return {"rule": rule, "rows_reopened": len(rows), "cards_restored": restored}


async def _main() -> None:
    from .db import session_scope

    p = argparse.ArgumentParser(description="Swipe review queue tools")
    p.add_argument("--sync", action="store_true", help="fill the machine-fed decks now")
    p.add_argument("--autoclear-entity", action="store_true", help="resolve the rows --rule matches, no text change")
    p.add_argument("--rule", default=AUTOCLEAR_RULE, choices=AUTOCLEAR_RULES)
    p.add_argument("--apply", action="store_true", help="with --autoclear-entity: write (default: dry run)")
    p.add_argument("--revert-rule", choices=AUTOCLEAR_RULES, help="undo an applied auto-clear")
    a = p.parse_args()
    async with session_scope() as db:
        if a.revert_rule:
            print(json.dumps(await revert_autoclear(db, a.revert_rule), indent=1))
        if a.autoclear_entity:
            print(json.dumps(await autoclear_entity(db, apply=a.apply, rule=a.rule), indent=1, default=str))
        if a.sync:
            print(await sync_all(db, force=True))
        print(await deck_counts(db))


if __name__ == "__main__":
    asyncio.run(_main())


__all__ = [
    "DECKS",
    "ProposalLimit",
    "VerdictError",
    "apply_verdict",
    "autoclear_entity",
    "create_proposal",
    "deck_counts",
    "enqueue_card",
    "entity_value_tier",
    "exact_roster_member",
    "may_decide",
    "next_cards",
    "revert_autoclear",
    "sync_all",
    "undo_last",
    "withdraw_proposal",
]
