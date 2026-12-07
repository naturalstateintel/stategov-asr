"""Structured committee votes and motion outcomes from hearing transcripts (B-08).

The product is a list of committee actions per hearing, in the shape the
StateGov app reads as `bill.committee_actions` (F-123):

    {"hearing_id", "bill_id", "committee_name", "date", "motion_type",
     "outcome", "vote_type", "yeas", "nays", "named_nays", "start_ms",
     "cited_segs"}

Two sources produce candidates, and both go through one deterministic gate:

- `parse_committee_actions`: a heuristic parser for the plain phrases
  Arkansas committees use ("do pass", "do pass as amended", "motion carries",
  "the bill is deferred", "8 to 2"). No model call.
- `extract_committee_actions`: one structured JSON pass over the same numbered
  public transcript the recap pass reads (`transcript.PromptTranscript`).

`validate_committee_actions` is the gate. Trust is the product, so it is
strict in the same way the recap gate is:

- an action without valid citations into the transcript is dropped
- the bill must be said in the cited text, and the motion phrase too
- `start_ms` comes from the earliest cited segment, never from the candidate
- `hearing_id`, `committee_name` and `date` come from the caller, never from
  the candidate
- a named nay survives only when it is a verified speaker name, or the name is
  said verbatim in the cited text; everything else is dropped, never guessed
- the outcome, vote type and tally are kept only when the cited text says them;
  an ungrounded outcome becomes "other" and an ungrounded tally or vote type
  becomes null
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .llm import Complete, Completion
from .moments import (
    DIGIT_GROUP_RE,
    NUMBER_WORDS,
    bill_said_in_text,
    bills_said,
    normalize_bill_token,
    parse_json_loose,
)
from .transcript import PromptTranscript, collapse

PROMPT_VERSION = "committee-actions-1"
MAX_OUTPUT_TOKENS = 2500
MAX_ACTIONS = 60
MAX_CITES_PER_ACTION = 12
# A committee is never larger than this; a bigger tally is a misread.
MAX_VOTES = 60
MAX_NAMED_NAYS = 20
MAX_NAME_CHARS = 80

MOTION_TYPES = (
    "do_pass", "do_pass_as_amended", "do_not_pass", "amend", "refer",
    "defer", "withdraw", "table", "expunge", "reconsider",
)
OUTCOMES = ("passed", "failed", "deferred", "withdrawn", "other")
VOTE_TYPES = ("roll_call", "voice", "unanimous")

_MOTION_ALIASES = {
    "do_pass": "do_pass", "dp": "do_pass", "pass": "do_pass",
    "do_pass_as_amended": "do_pass_as_amended", "do_pass_amended": "do_pass_as_amended",
    "dp_as_amended": "do_pass_as_amended", "do_pass_with_amendment": "do_pass_as_amended",
    "do_not_pass": "do_not_pass", "dnp": "do_not_pass",
    "amend": "amend", "amendment": "amend", "adopt_amendment": "amend",
    "refer": "refer", "re_refer": "refer", "rerefer": "refer", "referral": "refer", "referred": "refer",
    "defer": "defer", "deferred": "defer", "deferral": "defer",
    "withdraw": "withdraw", "withdrawn": "withdraw", "pull": "withdraw", "pulled": "withdraw",
    "table": "table", "tabled": "table",
    "expunge": "expunge", "expunged": "expunge",
    "reconsider": "reconsider", "reconsideration": "reconsider",
}
_OUTCOME_ALIASES = {
    "passed": "passed", "pass": "passed", "passes": "passed", "carried": "passed",
    "carries": "passed", "adopted": "passed", "approved": "passed", "do_pass": "passed",
    "failed": "failed", "fail": "failed", "fails": "failed", "rejected": "failed",
    "died": "failed", "lost": "failed", "defeated": "failed",
    "deferred": "deferred", "defer": "deferred", "held": "deferred",
    "withdrawn": "withdrawn", "withdraw": "withdrawn", "pulled": "withdrawn",
    "other": "other",
}
_VOTE_TYPE_ALIASES = {
    "roll_call": "roll_call", "rollcall": "roll_call", "roll": "roll_call", "recorded": "roll_call",
    "voice": "voice", "voice_vote": "voice",
    "unanimous": "unanimous", "unanimously": "unanimous", "unanimous_consent": "unanimous",
    "without_objection": "unanimous",
}

# What the cited text must say for each motion type.
_MOTION_SAID = {
    "do_pass": re.compile(r"\bdo[\s-]+pass\b", re.I),
    "do_pass_as_amended": re.compile(r"\bdo[\s-]+pass\b.{0,40}?\bamended\b", re.I),
    "do_not_pass": re.compile(r"\bdo\s+not\s+pass\b", re.I),
    "amend": re.compile(r"\bamend(?:ed|ment|ments|ing)?\b", re.I),
    "refer": re.compile(r"\b(?:re-?)?refer(?:red|ral|ring)?\b", re.I),
    "defer": re.compile(r"\bdefer(?:red|ral|ring)?\b", re.I),
    "withdraw": re.compile(r"\b(?:withdr[ae]w[a-z]*|pull(?:ed|ing)?\s+(?:the|my|this|that)\s+bill)\b", re.I),
    "table": re.compile(r"\btabl(?:e|ed|ing)\b", re.I),
    "expunge": re.compile(r"\bexpung(?:e|ed|ing)\b", re.I),
    "reconsider": re.compile(r"\breconsider(?:ed|ation)?\b", re.I),
}
# What the cited text must say for each outcome ("other" needs nothing).
_PASSED_RE = re.compile(
    r"\bmotion\s+(?:carries|carried|passes|passed|is\s+adopted|prevails)\b"
    r"|\b(?:you|we|bill|it)\s+(?:have|has|got|gets)\s+(?:a|your)\s+(?:good\s+)?do[\s-]+pass\b"
    r"|\b(?:bill|measure|resolution|amendment)\s+(?:passes|passed|is\s+adopted|has\s+been\s+adopted|is\s+approved|carries)\b"
    r"|\bayes\s+have\s+it\b|\byeas\s+have\s+it\b|\bit\s+carries\b|\b(?:it|that|which)\s+passes\b"
    r"|\b(?:amendment|motion)\s+(?:is\s+)?adopted\b|\bwithout\s+objection\b|\bso\s+ordered\b",
    re.I,
)
_FAILED_RE = re.compile(
    r"\bmotion\s+(?:fails|failed|dies|died|does\s+not\s+(?:carry|pass|prevail))\b"
    r"|\b(?:bill|measure|resolution|amendment)\s+(?:fails|failed|does\s+not\s+pass|did\s+not\s+pass)\b"
    r"|\bnays\s+have\s+it\b|\bnoes\s+have\s+it\b|\bfails\s+(?:for\s+)?(?:lack|want)\s+of\b"
    r"|\b(?:it|that)\s+fails\b|\bdid\s+not\s+get\s+(?:a|the)\s+(?:do\s+pass|votes?)\b",
    re.I,
)
_DEFERRED_RE = re.compile(r"\bdefer(?:red|ral)?\b", re.I)
_WITHDRAWN_RE = _MOTION_SAID["withdraw"]
_OUTCOME_SAID = {
    "passed": _PASSED_RE,
    "failed": _FAILED_RE,
    "deferred": _DEFERRED_RE,
    "withdrawn": _WITHDRAWN_RE,
}
_ROLL_CALL_RE = re.compile(
    r"\broll[\s-]*call\b|\bcall\s+(?:the|a)\s+roll\b|\bcall\s+the\s+vote\b|\brecorded\s+vote\b", re.I
)
_VOICE_RE = re.compile(
    r"\ball\s+(?:those\s+)?in\s+favor\b|\bsay\s+(?:aye|yes|no|nay)\b|\bvoice\s+vote\b"
    r"|\bayes\s+have\s+it\b|\bnays\s+have\s+it\b|\ball\s+(?:those\s+)?opposed\b",
    re.I,
)
_UNANIMOUS_RE = re.compile(
    r"\bunanimous(?:ly)?\b|\bwithout\s+objection\b|\bno\s+objections?\b|\bhearing\s+(?:none|no\s+(?:objection|nays|noes|opposition))\b"
    r"|\bno\s+(?:nays|noes|no\s+votes|opposition)\b|\bnone\s+opposed\b",
    re.I,
)

# Tallies said aloud: "8 to 2", "8-2", "eight to two", "8 ayes, 2 nays",
# "8 yeas and 2 nays", "8 in favor, 2 opposed", "8 yes votes and 2 no votes".
_NUM = r"(\d{1,3}|" + "|".join(sorted((w for n, w in NUMBER_WORDS.items() if n <= 60), key=len, reverse=True)) + r")"
_YES_WORD = r"(?:ayes?|yeas?|yes(?:es)?(?:\s+votes?)?|votes?\s+(?:in\s+favor|for)|in\s+favor|for)"
_NO_WORD = r"(?:nays?|noes|nos|no(?:\s+votes?)?|votes?\s+against|against|opposed|in\s+opposition)"
# A bare "N to M" or "N-M" counts only beside vote words, so "5 to 10 years"
# or a code section ("26-51-101") is never read as a tally.
_VOTE_CONTEXT = r"(?:vote[sd]?|tally|count|by\s+a|passe[sd]|carrie[sd]|fail(?:s|ed)|adopted|prevail(?:s|ed))"
_PAIR = rf"(?<![\d-]){_NUM}(?:\s+to\s+|\s*-\s*){_NUM}(?![\d-])"
_TALLY_RES = [
    re.compile(rf"\b{_NUM}\s+{_YES_WORD}\W{{1,3}}(?:and\s+|with\s+)?{_NUM}\s+{_NO_WORD}\b", re.I),
    re.compile(rf"\b{_VOTE_CONTEXT}\W+(?:(?:is|was|of|being|are|were)\W+)?{_PAIR}", re.I),
    re.compile(rf"{_PAIR}\s+(?:vote|margin|tally)\b", re.I),
]
_WORD_VALUE = {w: n for n, w in NUMBER_WORDS.items()}

_HONORIFIC_RE = re.compile(
    r"^(?:Rep\.?|Representative|Sen\.?|Senator|Chairman|Chairwoman|Chair|Vice\s+Chair|Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s+",
    re.I,
)
_HON_FORMS = r"(?:Rep\.?|Representative|Sen\.?|Senator|Chairman|Chairwoman|Chair|Vice\s+Chair|Mr\.?|Ms\.?|Mrs\.?|Dr\.?)"


@dataclass
class ActionMeta:
    proposed: int = 0
    kept: int = 0
    drops: dict[str, int] = field(default_factory=dict)
    names_dropped: int = 0

    def drop(self, reason: str) -> None:
        self.drops[reason] = self.drops.get(reason, 0) + 1

    def line(self) -> str:
        d = ", ".join(f"{k}={v}" for k, v in sorted(self.drops.items()))
        extra = f", names_dropped={self.names_dropped}" if self.names_dropped else ""
        return f"{self.kept}/{self.proposed} kept" + (f" ({d}{extra})" if d or extra else "")


@dataclass(frozen=True)
class _Seg:
    key: int  # the number a candidate cites
    idx: int  # transcript_segments.idx, what cited_segs stores
    start_ms: int
    text: str
    verified_name: str | None


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _segments(transcript_segments: Mapping[int, Any] | Iterable[Any]) -> dict[int, _Seg]:
    """Accept the recap pass's `{num: PromptSegment}` mapping, or any iterable
    of segments (objects or dicts) with `idx`, `start_ms` and `text`, keyed by
    `num` when present, else by `idx`."""
    if isinstance(transcript_segments, Mapping):
        items = list(transcript_segments.items())
    else:
        items = []
        for s in transcript_segments:
            num = _get(s, "num")
            items.append((num if num is not None else _get(s, "idx"), s))
    out: dict[int, _Seg] = {}
    for key, s in items:
        idx, start = _get(s, "idx"), _get(s, "start_ms")
        if not _is_int(key) or not _is_int(idx) or not _is_int(start):
            continue
        out[int(key)] = _Seg(
            key=int(key), idx=int(idx), start_ms=max(0, int(start)),
            text=collapse(str(_get(s, "text") or "")), verified_name=_get(s, "verified_name"),
        )
    return out


def _is_int(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and int(v) == v


def _slug(v: object) -> str:
    return re.sub(r"[^a-z]+", "_", str(v or "").strip().lower()).strip("_")


def normalize_motion_type(v: object) -> str | None:
    return _MOTION_ALIASES.get(_slug(v))


def normalize_outcome(v: object) -> str | None:
    return _OUTCOME_ALIASES.get(_slug(v))


def normalize_vote_type(v: object) -> str | None:
    return _VOTE_TYPE_ALIASES.get(_slug(v))


def _count(v: object) -> int | None:
    """A vote count: a non-negative whole number no larger than a committee."""
    if isinstance(v, str) and re.fullmatch(r"\s*\d{1,3}\s*", v):
        v = int(v)
    if not _is_int(v):
        return None
    n = int(v)  # type: ignore[arg-type]
    return n if 0 <= n <= MAX_VOTES else None


def _num_value(tok: str) -> int:
    return int(tok) if tok.isdigit() else _WORD_VALUE[tok.lower()]


def tallies_said(text: str) -> set[tuple[int, int]]:
    """Every (yeas, nays) pair said in the text as a tally. Exposed for tests."""
    text = DIGIT_GROUP_RE.sub("", text)
    out: set[tuple[int, int]] = set()
    for rx in _TALLY_RES:
        for m in rx.finditer(text):
            y, n = _num_value(m.group(1)), _num_value(m.group(2))
            if y <= MAX_VOTES and n <= MAX_VOTES:
                out.add((y, n))
    return out


def _core_name(name: str) -> str:
    return collapse(_HONORIFIC_RE.sub("", collapse(name))).rstrip(".,;")


def _name_tokens(name: str) -> list[str]:
    return [re.sub(r"'s$", "", t).lower().rstrip(".,") for t in _core_name(name).split()]


def _name_grounded(name: str, cited_text: str, verified: list[str]) -> bool:
    """A named nay is grounded when its words belong to one verified speaker
    name (allowed speakers, or a cited segment's verified label), or the name
    is said verbatim in the cited text (with or without its honorific)."""
    tokens = _name_tokens(name)
    if not tokens or any(not re.fullmatch(r"[a-z][a-z'\-]*|[a-z]", t) for t in tokens):
        return False
    for v in verified:
        vt = set(_name_tokens(v))
        if vt and set(tokens) <= vt:
            return True
    phrase = r"\s+".join(re.escape(t) + (r"\.?" if len(t) == 1 else "") for t in tokens)
    return bool(re.search(rf"(?<![\w'])(?:{_HON_FORMS}\s+)?{phrase}(?:'s)?(?![\w'])", cited_text, re.I))


def _filter_names(
    raw: object, cited_text: str, verified: list[str], meta: ActionMeta | None
) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[frozenset[str]] = set()
    for v in raw[: MAX_NAMED_NAYS * 2]:
        if not isinstance(v, str):
            if meta:
                meta.names_dropped += 1
            continue
        name = collapse(v)
        if (
            not name
            or len(name) > MAX_NAME_CHARS
            or re.search(r"unidentified|unknown|speaker\s+[a-z0-9]\b", name, re.I)
            or not _name_grounded(name, cited_text, verified)
        ):
            if meta:
                meta.names_dropped += 1
            continue
        key = frozenset(_name_tokens(name))
        # "Rep. Doe" after "Rep. Jane Doe" (or the reverse) is the same person.
        if any(key <= k or k <= key for k in seen):
            continue
        seen.add(key)
        out.append(name)
        if len(out) >= MAX_NAMED_NAYS:
            break
    return out


def _cited(raw: dict, segs: dict[int, _Seg]) -> list[_Seg] | None:
    """The candidate's cited segments, or None when any citation is missing,
    malformed, or not in the transcript."""
    vals = raw.get("cited_segs", raw.get("segs"))
    if not isinstance(vals, list) or not vals or len(vals) > MAX_CITES_PER_ACTION:
        return None
    keys: list[int] = []
    for v in vals:
        if not _is_int(v) or int(v) not in segs:
            return None
        if int(v) not in keys:
            keys.append(int(v))
    return [segs[k] for k in sorted(keys)]


def _gate_one(
    raw: object,
    segs: dict[int, _Seg],
    allowed_speakers: list[str],
    meta: ActionMeta,
) -> dict | None:
    if not isinstance(raw, dict):
        meta.drop("malformed")
        return None
    cited = _cited(raw, segs)
    if cited is None:
        meta.drop("citations")
        return None
    cited_text = " | ".join(s.text for s in cited)
    joined = " ".join(s.text for s in cited)

    bill = normalize_bill_token(str(raw.get("bill_id") or raw.get("bill") or ""))
    if not bill:
        meta.drop("bill_missing")
        return None
    if not bill_said_in_text(bill, joined):
        meta.drop("bill_unsaid")
        return None

    motion = normalize_motion_type(raw.get("motion_type") or raw.get("motion"))
    if motion is None:
        meta.drop("motion_type")
        return None
    if not _MOTION_SAID[motion].search(joined):
        meta.drop("motion_unsaid")
        return None

    outcome = normalize_outcome(raw.get("outcome")) or "other"
    rx = _OUTCOME_SAID.get(outcome)
    if rx is not None and not rx.search(joined):
        outcome = "other"

    yeas, nays = _count(raw.get("yeas")), _count(raw.get("nays"))
    tallies = tallies_said(joined)
    if (raw.get("yeas") is not None and yeas is None) or (raw.get("nays") is not None and nays is None):
        # A malformed count (negative, fractional, too large) voids the tally.
        yeas = nays = None
    elif yeas is not None and nays is not None:
        if (yeas, nays) not in tallies:
            yeas = nays = None
    elif yeas is not None or nays is not None:
        # Half a tally is kept only when the whole tally said aloud has it.
        if not any((yeas is None or y == yeas) and (nays is None or n == nays) for y, n in tallies):
            yeas = nays = None
        else:
            match = next((y, n) for y, n in tallies if (yeas is None or y == yeas) and (nays is None or n == nays))
            yeas, nays = match

    vote_type = normalize_vote_type(raw.get("vote_type"))
    vote_said = {
        "roll_call": bool(_ROLL_CALL_RE.search(joined)) or yeas is not None,
        "voice": bool(_VOICE_RE.search(joined)),
        "unanimous": bool(_UNANIMOUS_RE.search(joined)),
    }
    if vote_type is not None and not vote_said[vote_type]:
        vote_type = None

    verified = [*allowed_speakers, *(s.verified_name for s in cited if s.verified_name)]
    named_nays = _filter_names(raw.get("named_nays"), cited_text, verified, meta)

    # Contradictions are resolved toward saying less.
    if vote_type == "unanimous" and (nays or named_nays):
        vote_type = None
    if nays is not None and len(named_nays) > nays:
        meta.names_dropped += len(named_nays)
        named_nays = []

    return {
        "bill_id": bill,
        "motion_type": motion,
        "outcome": outcome,
        "vote_type": vote_type,
        "yeas": yeas,
        "nays": nays,
        "named_nays": named_nays,
        "start_ms": min(s.start_ms for s in cited),
        "cited_segs": sorted({s.idx for s in cited}),
    }


def validate_committee_actions(
    raw_items: object,
    transcript_segments: Mapping[int, Any] | Iterable[Any],
    allowed_speakers: Iterable[str] | None = None,
    *,
    hearing_id: object = None,
    committee_name: str | None = None,
    hearing_date: date | str | None = None,
    meta: ActionMeta | None = None,
) -> list[dict]:
    """Gate candidate actions against the transcript.

    `raw_items` is the candidate list (or a `{"actions": [...]}` object).
    Candidates cite `transcript_segments` by key: the prompt number for the
    recap pass's mapping, else the segment `num` or `idx`. Returns the actions
    that survive, in transcript order, in the F-123 shape; `cited_segs` holds
    `transcript_segments.idx` values. Pass `meta` to collect drop reasons.
    """
    meta = meta if meta is not None else ActionMeta()
    if isinstance(raw_items, dict):
        raw_items = raw_items.get("actions")
    items = raw_items if isinstance(raw_items, list) else []
    meta.proposed = len(items)
    segs = _segments(transcript_segments)
    allowed = [collapse(n) for n in (allowed_speakers or []) if isinstance(n, str) and collapse(n)]
    day = hearing_date.isoformat() if isinstance(hearing_date, date) else (hearing_date or None)

    kept: list[dict] = []
    seen: set[tuple] = set()
    for raw in items[: MAX_ACTIONS * 2]:
        action = _gate_one(raw, segs, allowed, meta)
        if action is None:
            continue
        key = (action["bill_id"], action["motion_type"], tuple(action["cited_segs"]))
        if key in seen:
            meta.drop("duplicate")
            continue
        seen.add(key)
        kept.append({
            "hearing_id": str(hearing_id) if hearing_id is not None else None,
            "bill_id": action["bill_id"],
            "committee_name": collapse(committee_name) if committee_name else None,
            "date": day,
            **{k: action[k] for k in (
                "motion_type", "outcome", "vote_type", "yeas", "nays",
                "named_nays", "start_ms", "cited_segs",
            )},
        })
        if len(kept) >= MAX_ACTIONS:
            break
    kept.sort(key=lambda a: (a["start_ms"], a["cited_segs"]))
    meta.kept = len(kept)
    return kept


# ---------------------------------------------------------------------------
# Heuristic parser (no model call)
# ---------------------------------------------------------------------------

# Motion phrases, longest first so "do pass as amended" never reads as "do pass".
_MOTION_PHRASES: list[tuple[str, re.Pattern[str]]] = [
    ("do_pass_as_amended", re.compile(r"\bdo[\s-]+pass\s+as\s+amended\b", re.I)),
    ("do_not_pass", re.compile(r"\bdo\s+not\s+pass\b", re.I)),
    ("do_pass", re.compile(r"\bdo[\s-]+pass\b", re.I)),
    ("expunge", re.compile(r"\b(?:motion|move[sd]?)\b.{0,30}\bexpunge\b", re.I)),
    ("reconsider", re.compile(r"\b(?:motion|move[sd]?)\b.{0,30}\breconsider\b", re.I)),
    ("table", re.compile(r"\b(?:motion|move[sd]?)\b.{0,30}\btable\b|\blay\b.{0,20}\bon\s+the\s+table\b", re.I)),
    ("amend", re.compile(
        r"\b(?:motion|move[sd]?)\b.{0,30}\b(?:adopt|amend)\b.{0,20}\bamendment\b|\bmotion\s+to\s+amend\b"
        r"|\bmove[sd]?\s+(?:that\s+)?(?:we\s+)?amend\b|\b(?:adopt|adoption\s+of)\s+(?:the\s+)?amendment\b",
        re.I,
    )),
    ("refer", re.compile(r"\b(?:motion|move[sd]?)\b.{0,30}\b(?:re-?)?refer\b", re.I)),
    ("defer", re.compile(
        r"\b(?:bill|measure|it|that)\s+(?:is|will\s+be|has\s+been|stands|be)\s+deferred\b"
        r"|\b(?:motion|move[sd]?)\b.{0,30}\bdefer\b|\b(?:i'?d|i\s+would|i'?ll|i\s+will|we'?ll|we\s+will)\s+(?:like\s+to\s+)?defer\b",
        re.I,
    )),
    ("withdraw", re.compile(
        r"\b(?:bill|measure)\s+(?:is|has\s+been|will\s+be)\s+withdrawn\b"
        r"|\b(?:i'?d|i\s+would|i'?ll|i\s+will|we'?ll|we\s+will|i'?m\s+going\s+to|going\s+to)\s+(?:like\s+to\s+)?"
        r"(?:withdraw|pull)\s+(?:the|my|this|that)\s+bill\b|\bmotion\s+to\s+withdraw\b",
        re.I,
    )),
]
# A presenter asking for a do pass is not a motion.
_ASK_RE = re.compile(
    r"\b(?:ask|asking|appreciate|request|requesting|seek|seeking|want|hope|respectfully)\b.{0,30}\bdo[\s-]+pass\b", re.I
)
_MOVE_RE = re.compile(r"\b(?:move|moved|moves|motion|so\s+moved|i\s+make\s+(?:a|the)\s+motion)\b", re.I)
# Motions whose own phrase is their outcome when no vote follows.
_SELF_OUTCOME = {"defer": "deferred", "withdraw": "withdrawn"}
_SELF_OUTCOME_RE = {
    "defer": re.compile(r"\b(?:is|will\s+be|has\s+been|stands|be)\s+deferred\b|\b(?:i'?d|i\s+would|i'?ll|i\s+will|we'?ll|we\s+will)\s+(?:like\s+to\s+)?defer\b", re.I),
    "withdraw": _MOTION_PHRASES[-1][1],
}
_NAMED_NAY_RE = re.compile(
    rf"\b(?:record|minutes|journal)\s+(?:will\s+)?(?:reflect|show)s?\s+(?:that\s+)?({_HON_FORMS}\s+"
    r"[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)?)\s+(?:vot(?:ed|ing|es)\s+(?:no|nay|against)|as\s+(?:a\s+)?(?:no|nay))\b",
)
WINDOW = 6


def _motion_in(text: str) -> str | None:
    for motion, rx in _MOTION_PHRASES:
        if rx.search(text):
            return motion
    return None


def _outcome_in(text: str) -> str | None:
    if _FAILED_RE.search(text):
        return "failed"
    if _PASSED_RE.search(text):
        return "passed"
    return None


def parse_committee_actions(transcript_segments: Mapping[int, Any] | Iterable[Any]) -> list[dict]:
    """Candidate actions from the plain phrases committees use, no model call.

    Walks the transcript in order, tracking the last bill said. A motion phrase
    opens a candidate; the next few segments are read for its outcome, tally
    and vote type. A candidate is emitted only when an outcome is said (or,
    for a deferral or withdrawal, the phrase is itself the outcome). The
    candidates cite segment keys and still go through
    `validate_committee_actions`.
    """
    segs = _segments(transcript_segments)
    keys = sorted(segs)
    out: list[dict] = []
    bill: str | None = None
    bill_key: int | None = None
    i = 0
    while i < len(keys):
        k = keys[i]
        text = segs[k].text
        said = bills_said(text)
        if said:
            bill, bill_key = said[-1], k
        motion = _motion_in(text)
        if motion is None or bill is None or (
            motion.startswith("do_") and _ASK_RE.search(text) and not _MOVE_RE.search(text) and not _outcome_in(text)
        ):
            i += 1
            continue

        cited = {k}
        if bill_key is not None:
            cited.add(bill_key)
        outcome = _outcome_in(text)
        outcome_at = i if outcome else None
        j = i + 1
        while outcome is None and j < len(keys) and j <= i + WINDOW:
            t = segs[keys[j]].text
            # A new bill or another motion closes the window.
            if bills_said(t) and not bill_said_in_text(bill, t):
                break
            nxt = _motion_in(t)
            if nxt is not None and nxt != motion and not _outcome_in(t):
                break
            cited.add(keys[j])
            outcome = _outcome_in(t)
            if outcome:
                outcome_at = j
            j += 1
        if outcome is None and motion in _SELF_OUTCOME and _SELF_OUTCOME_RE[motion].search(text):
            outcome, outcome_at = _SELF_OUTCOME[motion], i
        if outcome is None:
            i += 1
            continue
        # Only the segments up to the outcome are cited.
        cited = {c for c in cited if c <= keys[outcome_at] or c == bill_key}
        joined = " ".join(segs[c].text for c in sorted(cited))
        tallies = sorted(tallies_said(joined))
        yeas, nays = tallies[0] if len(tallies) == 1 else (None, None)
        if _ROLL_CALL_RE.search(joined) or yeas is not None:
            vote_type = "roll_call"
        elif _UNANIMOUS_RE.search(joined):
            vote_type = "unanimous"
        elif _VOICE_RE.search(joined):
            vote_type = "voice"
        else:
            vote_type = None
        named = [m.group(1) for m in _NAMED_NAY_RE.finditer(joined)]
        # Keep the bill mention and the closest segments within the cap.
        ordered = sorted(cited)
        if len(ordered) > MAX_CITES_PER_ACTION:
            ordered = sorted({bill_key, *ordered[-(MAX_CITES_PER_ACTION - 1):]} - {None})
        out.append({
            "bill_id": bill, "motion_type": motion, "outcome": outcome, "vote_type": vote_type,
            "yeas": yeas, "nays": nays, "named_nays": named, "cited_segs": ordered,
        })
        i = outcome_at + 1
    return out


# ---------------------------------------------------------------------------
# Model pass
# ---------------------------------------------------------------------------

COMMITTEE_ACTIONS_JSON_INSTRUCTION = "\n".join([
    "You are recording the committee actions taken in the Arkansas legislative committee hearing above.",
    "List every motion the committee took up on a bill or resolution and what happened to it.",
    "",
    "Return ONLY a JSON object (no prose, no markdown fences) with this exact shape:",
    '{"actions": [{"bill_id": "HB1001", "motion_type": "do_pass", "outcome": "passed", "vote_type": "voice",'
    ' "yeas": null, "nays": null, "named_nays": [], "cited_segs": [<segment numbers>]}]}',
    "",
    "Field rules (trust is the product, do not loosen):",
    "- motion_type is one of: " + ", ".join(MOTION_TYPES) + ".",
    "- outcome is one of: " + ", ".join(OUTCOMES) + ". Use other when the result is not said.",
    "- vote_type is one of: " + ", ".join(VOTE_TYPES) + ", or null when not said.",
    "- yeas and nays only when a tally is said aloud (for example \"8 to 2\" or \"8 ayes, 2 nays\"); otherwise null.",
    "- named_nays lists members said to vote no, by the name used in the transcript. Never guess. Never name an Unidentified speaker.",
    "- cited_segs lists 1 to 12 segment numbers from the [N] brackets: the segment where the bill is named, the motion, and the result.",
    "- The bill number must be said in a cited segment. A presenter asking for a do pass is not a motion.",
    "- Skip procedural motions that are not about a bill (minutes, adjournment).",
    '- If no actions were taken, return {"actions": []}.',
])


async def extract_committee_actions(
    complete: Complete,
    model: str,
    pt: PromptTranscript,
    *,
    allowed_speakers: Iterable[str] | None = None,
    committee_name: str | None = None,
    hearing_date: date | None = None,
    hearing_id: object = None,
    meta: ActionMeta | None = None,
) -> tuple[list[dict], Completion]:
    """One structured pass over the numbered public transcript (the same
    cached prompt prefix the moments and recap passes send), gated. Returns
    the surviving actions and the completion (for the budget ledger)."""
    completion = await complete(model, pt.text, COMMITTEE_ACTIONS_JSON_INSTRUCTION, MAX_OUTPUT_TOKENS)
    parsed = parse_json_loose(completion.text)
    actions = validate_committee_actions(
        parsed or {"actions": []},
        pt.segments,
        allowed_speakers,
        hearing_id=hearing_id if hearing_id is not None else pt.hearing_id,
        committee_name=committee_name,
        hearing_date=hearing_date,
        meta=meta,
    )
    return actions, completion


def heuristic_committee_actions(
    transcript_segments: Mapping[int, Any] | Iterable[Any],
    allowed_speakers: Iterable[str] | None = None,
    *,
    hearing_id: object = None,
    committee_name: str | None = None,
    hearing_date: date | str | None = None,
    meta: ActionMeta | None = None,
) -> list[dict]:
    """The zero-model path: parse, then gate."""
    return validate_committee_actions(
        parse_committee_actions(transcript_segments),
        transcript_segments,
        allowed_speakers,
        hearing_id=hearing_id,
        committee_name=committee_name,
        hearing_date=hearing_date,
        meta=meta,
    )
