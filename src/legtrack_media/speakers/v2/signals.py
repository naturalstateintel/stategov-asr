"""Per-turn non-voice evidence for speaker-ID v2.

Prod has no video or face signals, so a turn's row carries two families:
  text   a chair recognition of this turn's speaker at the end of the previous
         turn, a self-introduction, or a verified LLM reader claim;
  intro  a self-introduction (the speaker saying their own name).
Rows hold identity keys; `identities` maps each key to its display name.

Regex detectors are the prod evidence patterns (speakers/evidence/patterns.py)
applied per turn, with the research timing rules. The LLM reader's verified
claims fill an empty text slot; a claim that disagrees with a regex cue blanks
the turn (ambiguous evidence refuses). Pure: no DB, no I/O.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any

from ..evidence.patterns import (
    RECOGNIZE_LEAD,
    RECOGNIZE_TAIL,
    ROLL_CALL_MARKERS,
    SEAT_REF,
    find_self_intro,
)
from ..evidence.roster import clean_name, match_legislator
from .reader import (
    TITLES,
    Identity,
    _name_toks,
    ext_identity,
    leg_identity,
    resolve_ext,
    same_person,
)

# The recognized member speaks next: the next turn must start within this gap and
# the recognition must sit at the end of the chair's turn.
RECOG_MAX_GAP_MS = 4000
RECOG_TAIL_CHARS = 40
_MEMBER = r"(?:representative|senator|rep\.?|sen\.?)\s+(?P<name>[A-Z][a-zA-Z'\u2019-]+)"
_BARE = re.compile(r"(?:^|[.!?]\s*)" + _MEMBER + r"[.!?]?\s*$", re.I)
_BACK = re.compile(r"^\s*(?:thank you[,\s]+" + _MEMBER + r"\b)", re.I)
_DIRECT = re.compile(r"^\s*" + _MEMBER + r",\s*(?:I\b|that\b|thank\b|your\b|yes\b|no\b)", re.I)
_SURNAME = re.compile(r"^\s*([A-Z][a-zA-Z'\u2019-]+)\s+with\s+[A-Z][\w&-]+")
_SELF = re.compile(r"\b(my name is|i am|i'm|this is)\b", re.I)


def _resolve_intro(name: str, text: str, legislators: list[dict], witnesses: list[str],
                   known: list[str], leg_surnames: set[str]) -> Identity | None:
    leg = match_legislator(name, legislators)
    if leg is not None:
        r = next(r for r in legislators if str(r.get("id")) == leg[0])
        return leg_identity(r)
    toks = _name_toks(name, set())
    if not toks or toks[-1] in leg_surnames:
        return None  # a legislator's surname that did not resolve uniquely: refuse
    n = resolve_ext(name, witnesses, text, known)
    return ext_identity(n) if n else None


def regex_signals(turns: list[Any], legislators: list[dict], witnesses: list[str],
                  known_externals: list[str], *, cues: dict | None = None) -> tuple[dict[int, dict], dict[str, Identity]]:
    """Self-intro and chair-recognition cues per turn. `turns` = segments in order."""
    leg_surnames = {t[-1] for r in legislators if (t := _name_toks(r.get("full_name") or "", set()))}
    rows: dict[int, dict] = {}
    ids: dict[str, Identity] = {}

    def record(i, ident, kind, source, quote):
        if cues is not None:
            cues.setdefault(i, []).append({"key": ident.key, "cue_kind": kind,
                                           "cue_start_ms": int(source.start_ms), "cue_seg_idx": int(source.idx), "cue_quote": quote.strip()})

    def put(i: int, fam: str, ident: Identity) -> None:
        row = rows.setdefault(i, {"text": "", "intro": ""})
        if row.get("conflict") or any(row[f] and row[f] != ident.key for f in ("text", "intro")):
            row.update(text="", intro="", conflict=True)
        else:
            row[fam] = ident.key
        ids[ident.key] = ident

    for p, s in enumerate(turns):
        text = s.text or ""
        if not text or SEAT_REF.search(text) or ROLL_CALL_MARKERS.search(text):
            continue
        hit = find_self_intro(text)
        if hit:
            ident = _resolve_intro(hit[0], text, legislators, witnesses, known_externals, leg_surnames)
            if ident:
                record(int(s.idx), ident, "self_intro", s, text[hit[1]:hit[1]+200])
                put(int(s.idx), "intro", ident)
                put(int(s.idx), "text", ident)
        elif cues is not None and (m := _SURNAME.match(text)):
            # A surname alone may corroborate an external voice, never seed fusion.
            hits = {ext_identity(n).key: ext_identity(n) for n in witnesses + known_externals
                    if n.split() and n.split()[-1].casefold() == m[1].casefold()}
            if len(hits) == 1 and m[1].casefold() not in leg_surnames:
                record(int(s.idx), next(iter(hits.values())), "surname_org", s, text[:160])
        if p and (m := _BACK.match(text) or _DIRECT.match(text)):
            prev = turns[p-1]
            leg = match_legislator(m["name"], legislators)
            if leg and 0 <= int(s.start_ms) - int(prev.end_ms) <= RECOG_MAX_GAP_MS:
                who = leg_identity(next(r for r in legislators if str(r["id"]) == leg[0]))
                record(int(prev.idx), who, "back_address", s, text[:160])
                put(int(prev.idx), "text", who)
        if p + 1 >= len(turns):
            continue
        nxt = turns[p + 1]
        if not 0 <= int(nxt.start_ms) - int(s.end_ms) <= RECOG_MAX_GAP_MS:
            continue
        rec: dict[str, Identity] = {}
        for rx in (RECOGNIZE_TAIL, RECOGNIZE_LEAD, _BARE):
            for m in rx.finditer(text):
                if m.end() < len(text) - RECOG_TAIL_CHARS:
                    continue
                if rx is _BARE and len(text) - m.start("name") > RECOG_TAIL_CHARS:
                    continue
                leg = match_legislator(clean_name(m.group("name")) or "", legislators)
                if leg is not None:
                    r = next(r for r in legislators if str(r.get("id")) == leg[0])
                    rec[leg[0]] = leg_identity(r)
                    record(int(nxt.idx), rec[leg[0]], "chair_tail", s, text[-160:])
        if len(rec) == 1 and not rows.get(int(nxt.idx), {}).get("intro"):
            put(int(nxt.idx), "text", next(iter(rec.values())))
    return rows, ids


def merge_llm(rows: dict[int, dict], ids: dict[str, Identity], llm_ok: dict[int, dict]) -> dict[str, int]:
    """Fold verified reader claims into the rows (in place). A claim whose cue is in
    the same turn and reads as a self-introduction naming the person counts as an
    intro. Returns merge counts."""
    st = {"llm_filled": 0, "llm_agreed": 0, "llm_disagreed": 0, "llm_intro": 0}
    for i, c in llm_ok.items():
        ident: Identity = c["identity"]
        ids.setdefault(ident.key, ident)
        r = rows.setdefault(i, {"text": "", "intro": ""})
        if r.get("conflict"):
            st["llm_disagreed"] += 1
            continue
        cur = [k for k in (r["text"], r["intro"]) if k]
        if any(k != ident.key and not same_person(ids[k].display_name, ident.display_name) for k in cur):
            r["text"] = r["intro"] = ""
            st["llm_disagreed"] += 1
            continue
        if cur:
            st["llm_agreed"] += 1
        else:
            r["text"] = ident.key
            st["llm_filled"] += 1
        cue = c.get("cue", "")
        sur = ident.display_name.split()[-1].lower() if ident.display_name.split() else ""
        if (not r["intro"] and int(c.get("cue_turn", -1)) == i and _SELF.search(cue)
                and sur and sur in cue.lower()):
            r["intro"] = r["text"]
            st["llm_intro"] += 1
    return st


def mark_regex_only(rows: dict[int, dict], llm_ok: dict[int, dict]) -> int:
    """The reader read this hearing and made no claim for a turn the regex named:
    flag the row `regex_only` (fusion then wants voice support). Returns the count."""
    n = 0
    for i, r in rows.items():
        if r.get("text") and i not in llm_ok:
            r["regex_only"] = True
            n += 1
    return n


SPELL_MIN = 0.8  # surname similarity for two spellings of one external's name


def merge_spellings(rows: dict[int, dict], ids: dict[str, Identity], trusted: list[str] = ()) -> int:
    """One external person, two spellings: the transcript and the reader often
    spell a witness's name differently across a long hearing ("Michael Aikens"
    and "Michael Aikins"). Split, neither spelling gets enough turns for voice to
    carry it, and the two identities look like twins that refuse each other.
    External keys with the same first name and surnames this close are merged
    into one spelling (in place): a name on the witness list or already known
    from another hearing, else the one with the most cues. Legislators resolve against
    the roster and are never merged. Returns the number of keys merged away."""
    count = Counter(k for r in rows.values() for k in {r.get("text"), r.get("intro")} if k)
    vetted = {ext_identity(n).key for n in trusted}
    ext = sorted((k for k in count if k.startswith("ext:")), key=lambda k: (k not in vetted, -count[k], k))
    alias: dict[str, str] = {}
    for k in ext:
        a = _name_toks(ids[k].display_name, TITLES)
        if len(a) < 2 or len(a[-1]) < 4:
            continue
        for c in ext:
            if c == k:
                break
            if c in alias:
                continue
            b = _name_toks(ids[c].display_name, TITLES)
            if (len(b) >= 2 and b[0] == a[0] and len(b[-1]) >= 4
                    and difflib.SequenceMatcher(None, a[-1], b[-1]).ratio() >= SPELL_MIN):
                alias[k] = c
                break
    for r in rows.values():
        for fam in ("text", "intro"):
            if r.get(fam) in alias:
                r[fam] = alias[r[fam]]
    return len(alias)
