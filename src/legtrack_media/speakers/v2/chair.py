"""Chair step for speaker-ID v2: name the presiding officer (research `fuse2.chair_step`).

Turns with procedural language ("without objection", "you're recognized", ...)
are nearly all the presiding officer's, so a robust voice centroid of them is the
presiding voice. Independent sources then say who that is:
  voice    the library entry nearest the centroid (>= 0.6, margin >= 0.05)
  anchor   names already on the kept turns (>= 2 and >= 80% one name)
  mention  "Chairman X" in the transcript, resolved through the committee roster,
           then a unique jurisdiction surname (>= 2 and >= 80% one name)
  role     only when enabled: a sole roster chair stands as a source on its own;
           with co-chairs the role only confirms a co-chair another source
           already names (a lone co-chair row means the roster lost the other).
A name needs two agreeing sources and none naming anyone else. Off by default
(settings speaker_v2_chair / speaker_v2_chair_role) pending Tal's policy OK.
Pure: no DB, no I/O.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .fusion import unit
from .reader import _leg_names, leg_identity, resolve_leg

INBOUND = re.compile(r"\b(?:Madam|Mr\.?|Mister)\s+Chair(?:man|woman|person)?\b", re.I)
CUE = re.compile(
    r"call(?:ing)? (?:this |the )?(?:[a-z][a-z\s,&'-]{0,80}? )?to order|come to order|"
    r"motion (?:to adjourn|is adopted|has been made)|"
    r"without objection|all (?:those )?in favor|motion (?:passes|carries|fails)|meeting is adjourned"
    r"|(?:stand|we are|we're) adjourned|next (?:item )?on (?:our|the) agenda|you(?:'re| are) recognized"
    r"|the chair (?:recognizes|sees)|any (?:other|further) questions|seeing none|chair sees a quorum", re.I)
MENTION = re.compile(r"\b(?:Chairman|Chairwoman|Chairperson|Co-?[Cc]hair|Madam Chair|Chair)\s+([A-Z][a-z'-]+)")
MIN_ROSTER = 5  # a smaller committee roster is a stub: no roster sources


@dataclass(frozen=True)
class ChairParams:
    chair_t: float = 0.6
    margin: float = 0.05
    keep_t: float = 0.45
    iters: int = 3
    min_keep: int = 3
    min_keep_frac: float = 0.6
    role: bool = False


def _roster(roster: list[dict]) -> tuple[list[dict], set[str], str | None]:
    """(committee rows, chair/co-chair keys, sole chair key) from the hearing roster."""
    rows = [r for r in roster if r.get("committee")]
    chairs = {leg_identity(r).key for r in rows if r.get("role") in ("chair", "co_chair", "co-chair")}
    if len(rows) < MIN_ROSTER and len(chairs) < 2:
        return [], set(), None
    sole = [leg_identity(r).key for r in rows if r.get("role") == "chair"]
    return rows, chairs, (sole[0] if len(sole) == 1 and len(chairs) == 1 else None)


def _majority(c: Counter) -> str | None:
    if not c:
        return None
    n, k = c.most_common(1)[0]
    return n if k >= 2 and k >= 0.8 * sum(c.values()) else None


def chair_step(
    tv: dict[int, np.ndarray],
    texts: list[str],
    cue_texts: dict[int, str],
    named: dict[int, str],
    ent: dict[str, np.ndarray],
    roster: list[dict],
    p: ChairParams | None = None,
    *,
    room_present: set[str] | None = None,
) -> tuple[dict[int, str], dict]:
    """({turn: identity key} for the presiding turns, or {}; debug info).

    tv: turn -> voice (turns >= 1.5 s only); texts: every turn's text, in order (for
    mentions); cue_texts: turn -> text for the turns that may be procedural;
    room_present: optional set of legislator identity keys visually confirmed on
    dais nameplates (narrows co-chair candidates when present)."""
    p = p or ChairParams()
    indices = sorted(cue_texts)
    adjacent = {indices[j] for pos, i in enumerate(indices) if INBOUND.search(cue_texts[i] or "")
                for j in (pos - 1, pos + 1) if 0 <= j < len(indices)}
    cue = [i for i in tv if i in adjacent or CUE.search(cue_texts.get(i) or "")]
    dbg: dict = {"cue": len(cue)}
    if len(cue) < p.min_keep:
        return {}, dbg
    keep = cue
    for _ in range(p.iters):
        c = unit(np.mean([tv[i] for i in keep], 0))
        keep = [i for i in cue if float(tv[i] @ c) >= p.keep_t]
        if len(keep) < p.min_keep:
            return {}, {**dbg, "kept": len(keep)}
    dbg["kept"] = len(keep)
    if len(keep) < p.min_keep_frac * len(cue):
        return {}, {**dbg, "refused": "split"}

    votes: dict[str, str] = {}
    ns: list[str] = []
    sc = np.array([], dtype=np.float32)
    if len(ent) >= 2:
        ns = sorted(ent)
        sc = np.array([float(np.max(np.atleast_2d(ent[n]) @ c)) for n in ns])
        o = np.argsort(-sc)
        if sc[o[0]] >= p.chair_t and sc[o[0]] - sc[o[1]] >= p.margin:
            votes["voice"] = ns[o[0]]
    if (n := _majority(Counter(named[i] for i in keep if i in named))) is not None:
        votes["anchor"] = n
    rows, chairs, sole = _roster(roster)
    active_chairs = chairs
    if room_present and chairs:
        present_chairs = chairs & room_present
        if present_chairs:
            active_chairs = present_chairs
            dbg["visual_chairs"] = sorted(present_chairs)
            if len(present_chairs) == 1:
                sole_visual = next(iter(present_chairs))
                votes["visual"] = sole_visual
    candidates = active_chairs.intersection(ent)
    if p.role and len(candidates) >= 2 and ns:
        scores = dict(zip(ns, sc, strict=True))
        first, second = sorted(candidates, key=scores.get, reverse=True)[:2]
        if (scores[first] >= max(0.60, p.chair_t) and scores[first] - scores[second] >= 0.15
                and scores[first] >= max(sc)):
            votes["voice"] = first
        elif votes.get("voice") in candidates:
            # Global margin alone cannot break a close co-chair tie.
            del votes["voice"]
    legs = [r for r in roster if r.get("id") and r.get("full_name")]
    mc: Counter = Counter()
    for t in texts:
        for m in MENTION.finditer(t or ""):
            sur = m.group(1).lower()
            hit = [r for r in rows if sur in _leg_names(r)[1]]
            r = hit[0] if len(hit) == 1 else resolve_leg(m.group(1), legs)
            if r is not None:
                mc[leg_identity(r).key] += 1
    if (n := _majority(mc)) is not None:
        votes["mention"] = n
    if p.role and sole:
        votes["role"] = sole
    elif p.role and active_chairs and votes:
        for n in set(votes.values()):
            if n in active_chairs:
                votes["role"] = n
    dbg["votes"] = dict(votes)
    names = Counter(votes.values())
    if len(names) != 1 or next(iter(names.values())) < 2:
        return {}, {**dbg, "refused": "conflict" if len(names) > 1 else "one_source" if names else "no_source"}
    top = next(iter(names))
    return {i: top for i in keep}, dbg
