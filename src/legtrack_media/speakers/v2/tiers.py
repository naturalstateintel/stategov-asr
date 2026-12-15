"""Publish tier for a speaker-ID v2 name: "auto" (publish with no human touch) or
"suggest" (show to an operator first).

Set on the 38 truth hearings replayed against the live prod library
(2026-10-19): auto names 85.5% of truth speech time at 0.11% wrong by time; what
is left wrong at auto is mostly a second or two where a prod segment runs into
the next speaker. Lowering the library score to 0.7 adds 2 points of auto time
and 2 wrong legislator turns.

Text-evidence names (self-introductions, the chair step, the turn pass, which
already needs 0.75 with a 0.3 margin) are auto. Voice names need their own
score: library and cluster-centroid names 0.75, in-hearing cluster names 0.6.
A name with no voice score is never auto.

An external speaker (witness, agency staff) whose name nothing outside the
transcript vouches for is never auto either: the spelling comes from the ASR
alone, and on the truth hearings those names were 24% wrong by time ("Chris
McCoy" for Chris McKee). Vetted = on the hearing's witness list, a known
external speaker, or in the voice library from another hearing. Legislator
names come from the roster and are always vetted.

A legislator's name is not auto on a turn whose text addresses that legislator
by title after its first words ("Thank you, Senator. Representative Ferguson.
Thank you, Mr. Chairman, ..."): either someone else is speaking to them, or the
transcript merged the chair's recognition into their answer. On the truth set
that was the only kind of legislator name still wrong at auto.

A witness who introduces themselves is vetted when the name they say matches a
person on that meeting's witness list (Tal, 2026-10-26, D16b): first names
agree and surnames are close, to absorb ASR misspellings ("Baily Coton"). The
witness list's spelling then wins. Clerk rows often hold more than a name
("Huntsville School District - Mr. Bailey Cotton", several people on one JBC
row), so the person names are pulled out of each row first. The rule never fires
on a turn that addresses someone else by title and name ("Thank you, Senator
Rice. I'm ..."), since that turn may be the chair's words run into the witness's.
Pure: no I/O.
"""
from __future__ import annotations

import difflib
import re

from .reader import TITLES, Identity, _norm, ext_identity

AUTO = "auto"
SUGGEST = "suggest"
AUTO_SCORE = 0.75
CLUSTER_SCORE = 0.6
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
WIT_SUR_MIN = 0.75     # surname similarity between the spoken name and the list
INTRO_MAX_START = 300  # the self-introduction opens the turn
_INTRO = re.compile(r"\b(?:my name is|my name's|i am|i'm|i\u2019m)\s+((?:[A-Za-z][\w'\u2019.-]*\s*){1,4})", re.I)
_ADDRESS = re.compile(r"\b(?:senator|sen\.|representative|rep\.|mr\.?|ms\.?|mrs\.?|dr\.?|madam|director|secretary)"
                      r"\s+([A-Za-z][\w'\u2019-]*)", re.I)
# Words that end a spoken name or are not a person after a title ("Mr. Chair").
_NOT_NAME = TITLES | {"and", "with", "from", "the", "of", "for", "on", "at", "here", "today", "a", "an", "i", "im",
                      "am", "is", "to", "in", "this", "that", "your", "our", "my", "members", "member", "committee",
                      "co", "cochair", "chairwoman", "chairperson", "speaker", "pro", "tem", "representing",
                      "good", "morning", "afternoon", "evening", "thank", "thanks", "you", "yes", "sir", "maam"}
# A clerk-row part that names an organization, not a person.
_ORG = {"department", "division", "office", "school", "district", "commission", "board", "university", "college",
        "inc", "llc", "association", "county", "city", "council", "agency", "services", "authority", "center",
        "institute", "foundation", "company", "corporation", "group", "program", "state", "arkansas", "bureau"}


def addresses(text: str | None, name: str) -> bool:
    """True when `text`, past its first words, names `name` by title and surname."""
    toks = [w for w in re.sub(r"[,.]", " ", name or "").split() if w.lower() not in SUFFIXES]
    if not text or not toks:
        return False
    return re.search(r"[.?!,]\s+(?:senator|representative|rep\.|sen\.)\s+" + re.escape(toks[-1]) + r"\b",
                     text, re.IGNORECASE) is not None


def tier(method: str, score: float | None, vetted: bool = True, addressed: bool = False) -> str:
    if not vetted or addressed:
        return SUGGEST
    if method in ("anchor", "chair", "short-inherit") or method.startswith("turn-"):
        return AUTO
    if score is None:
        return SUGGEST
    return AUTO if score >= (CLUSTER_SCORE if method == "cluster" else AUTO_SCORE) else SUGGEST


def witness_people(rows: list[str]) -> list[str]:
    """Person names in clerk witness rows: each row split on line breaks, dashes and
    the wide gaps of column-typed rows ("Health Department      Cameron Witt"),
    honorifics and enumerations dropped, parts naming an organization skipped."""
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for part in re.split("\n|\\s[-\u2013\u2014]\\s|;|\t|\\s{3,}", row or ""):
            words = [w for w in re.sub(r"\([^)]*\)", " ", part.split(",")[0]).split()
                     if _norm(w) and _norm(w) not in TITLES and not _norm(w).isdigit()]
            toks = [_norm(w) for w in words]
            if 2 <= len(toks) <= 4 and not any(t in _ORG or t in _NOT_NAME for t in toks) and " ".join(toks) not in seen:
                seen.add(" ".join(toks))
                out.append(" ".join(words))
    return out


def witness_names(names: list[str], rows: list[str] = ()) -> list[str]:
    """What speakers are matched and vetted on: the witness names as stored, then
    each person named inside the clerk rows ("Org - Mr. Name, Title", several
    people on one row) that is not already among them."""
    out = [n.strip() for n in names if n and n.strip()]
    seen = {_norm(n) for n in out}
    for p in witness_people([r for r in rows if r] + out):
        if _norm(p) not in seen:
            seen.add(_norm(p))
            out.append(p)
    return out


def _close(a: list[str], b: list[str]) -> bool:
    """Same person, allowing ASR spelling slips: first names agree and surnames are close."""
    return (len(a) >= 2 and len(b) >= 2
            and (a[0][:3] == b[0][:3] or difflib.SequenceMatcher(None, a[0], b[0]).ratio() >= 0.75)
            and max(difflib.SequenceMatcher(None, x, b[-1]).ratio() for x in a[1:]) >= WIT_SUR_MIN)


def spoken_intro(text: str | None) -> list[str]:
    """Name tokens the speaker gives for themselves at the start of `text`, or []."""
    m = _INTRO.search(text or "")
    if m is None or m.start() > INTRO_MAX_START:
        return []
    toks: list[str] = []
    for w in re.split(r"[\s.,]+", m.group(1)):
        t = _norm(w)
        if not t:
            continue
        if t in _NOT_NAME:
            if toks or t not in TITLES:  # "I'm Dr. Ann Lee" yes, "I'm here with" no
                break
            continue
        toks.append(t)
    return toks[:3]


def addresses_other(text: str | None, own: list[str]) -> bool:
    """True when `text` names someone other than `own` (name tokens) by title."""
    for m in _ADDRESS.finditer(text or ""):
        t = _norm(m.group(1))
        if t and t not in _NOT_NAME and not any(difflib.SequenceMatcher(None, t, o).ratio() >= WIT_SUR_MIN
                                                for o in own):
            return True
    return False


def witness_intros(turn_rows: list[dict], people: list[str], text_of: dict[int, str | None],
                   vetted: set[str]) -> dict[str, Identity]:
    """External identities not yet vetted that introduce themselves, on an anchor turn
    that addresses no one else, with a name matching one witness-list person:
    identity key -> that person's identity (the list's spelling)."""
    plist = [(p, _norm(p).split()) for p in people]
    out: dict[str, Identity] = {}
    for r in turn_rows:
        key = r["identity_key"]
        if r["method"] != "anchor" or not key.startswith("ext:") or key in vetted or key in out:
            continue
        text = text_of.get(int(r["segment_idx"]))
        said = spoken_intro(text)
        shown = [t for t in _norm(r["display_name"]).split() if t not in TITLES]
        hits = {p for p, pt in plist if _close(said, pt) and _close(shown, pt)}
        if len(hits) != 1:
            continue
        p = hits.pop()
        if addresses_other(text, _norm(p).split() + said):
            continue
        out[key] = ext_identity(p)
    return out


def assign_tiers(turn_rows: list[dict], vetted: set[str], text_of: dict[int, str | None],
                 witnesses: list[str] = ()) -> dict[str, Identity]:
    """Set r["tier"] on each named turn row. `vetted`: the external identity keys
    something outside the transcript vouches for; `text_of`: segment idx -> text;
    `witnesses`: the hearing's witness-list rows. A witness vetted by their own
    introduction takes the list's spelling (rows renamed in place). Returns the
    renames: old identity key -> new identity."""
    renamed = witness_intros(turn_rows, witness_people(list(witnesses)), text_of, vetted) if witnesses else {}
    for r in turn_rows:
        if r["identity_key"] in renamed:
            idn = renamed[r["identity_key"]]
            r["identity_key"], r["display_name"] = idn.key, idn.display_name
    vetted = vetted | {i.key for i in renamed.values()}
    for r in turn_rows:
        leg = r["identity_key"].startswith("leg:")
        r["tier"] = tier(r["method"], r["score"], leg or r["identity_key"] in vetted,
                         leg and addresses(text_of.get(int(r["segment_idx"])), r["display_name"]))
    return renamed
