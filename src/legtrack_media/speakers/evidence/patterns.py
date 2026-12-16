"""Pure pattern + gate helpers for the text-evidence layer (M1). No I/O.

Grounded in real AR transcript samples (see docs/m1-text-evidence-spec.md). The
hard lesson from the adversarial review: AssemblyAI utterances are often
multi-speaker BLOBS (a 'my name is X' can sit deep inside a 3000+ char segment
that names several people), so a self-intro is trusted ONLY when it sits at the
opening of a single turn with no second person after it.
"""
from __future__ import annotations

import re

SELF_INTRO_NAME = re.compile(
    r"(?i:\b(?:my name(?: is|['\u2019]s)|i(?: am|['\u2019]m)|this is)\s+"
    r"(?:(?:dr|mr|mrs|ms|prof|representative|senator|rep|sen)\.?\s+)?)"
    r"(?P<name>[A-Z][a-zA-Z'\u2019-]+(?:\s+[A-Z][a-zA-Z'\u2019-]+){1,2})\b"
)
# Direct witness self-intro at the very opening of a turn after an optional brief
# greeting ("Craig Smith, Attorney for the Arkansas Department of Health.",
# "Mason Bishop with WorkEd Consulting."). Requires explicit title/org cue.
DIRECT_INTRO_NAME = re.compile(
    r"^(?i:(?:(?:good\s+(?:morning|afternoon|evening)|hello|hi|yes(?:\s+(?:sir|ma['\u2019]?am))?|"
    r"thank\s+you)(?:\s*,?\s*(?:mr\.?|mister|madam)?\s*(?:chair(?:man|woman|person)?|committee|members|everyone))?"
    r"[,.\s]+){0,2})"
    r"(?P<name>[A-Z][a-zA-Z'\u2019-]+(?:\s+[A-Z][a-zA-Z'\u2019-]+){1,2})"
    r"(?=(?:,\s*(?i:(?:the\s+)?(?:(?:executive|deputy|assistant|associate|chief|general|senior|state)\s+){0,2}"
    r"(?:attorney|counsel|director|secretary|commissioner|president|administrator|officer|manager|analyst|lobbyist|ceo|cfo))\b"
    r"|\s+(?i:with|from|representing)\s+(?i:the\s+)?[A-Z]))"
)
INTRO_MAX_START = 160
DIRECT_INTRO_MAX_START = 60

# Truncate a captured name span at the first clause boundary.
_BOUNDARY_WORDS = {
    "representative", "senator", "rep", "sen", "dr", "mr", "mrs", "ms", "prof", "house", "senate", "resolution", "committee", "amendment", "chair", "chairman", "madam",
    "here", "not", "just", "a", "an", "going", "this", "that", "thank", "your", "our", "today", "and", "with", "the", "from", "of", "i", "i'm", "im", "i've",
    "secretary", "director", "bureau", "department", "division", "office",
    "representing", "on", "for",
}

# A SECOND person introduced in the same segment => it is a blob, not one turn.
_SECOND_PERSON = re.compile(
    r",\s*[A-Z][a-zA-Z.'\u2019-]+\s+[A-Z][a-zA-Z.'\u2019-]+\s*,"  # ", Jessica Moore,"
)

# Seat references have NO district/county -> legislator lookup anywhere in the
# stack, so they must fail closed (emit nothing).
SEAT_REF = re.compile(
    r"\b(?:gentleman|gentlewoman|gentlelady|lady|member)\s+from\b"
    r"|\b[A-Z][a-z]+\s+county\b"
    r"|\bdistrict\s+\d+\b",
    re.IGNORECASE,
)

# Roll-call / vote-read context: never attribute or suggest inside these (names
# in a roll call are a list being read, not the speaker).
ROLL_CALL_MARKERS = re.compile(
    r"\b(roll call|all (?:those )?in favor|all opposed|the ayes have|"
    r"yeas and nays|those voting aye|a pair at the desk|record (?:my|the) vote|"
    r"vote (?:of the|is now)|call the roll)\b",
    re.IGNORECASE,
)

# --- chair-recognition regexes: RETAINED for M2, UNUSED in M1 ----------------
# (M1 ships chair-recognition as a non-surfacing stub because 'next distinct
# label' binding collapses onto shared catch-all witness labels in the real
# data; see docs/m1-text-evidence-spec.md.)
RECOGNIZE_TAIL = re.compile(
    r"\b(?:senator|representative|rep\.?|sen\.?)\s+(?P<name>[A-Z][a-zA-Z'\u2019.-]+)"
    r"\s*,?\s+you(?:'re| are)\s+recogniz",
    re.IGNORECASE,
)
RECOGNIZE_LEAD = re.compile(
    r"\b(?:the chair )?recogniz\w*\s+(?:senator|representative|rep\.?|sen\.?)\s+"
    r"(?P<name>[A-Z][a-zA-Z'\u2019.-]+)",
    re.IGNORECASE,
)


def extract_self_intro_name(raw_name: str) -> str | None:
    """Clean a regex-captured self-intro span to a 1-3 token personal name.

    Truncates at the first clause boundary (period, comma, or a boundary word
    like 'with'/'and'/'the'/a role noun). Returns None when nothing survives.
    Verified: 'Paula Stone. I am with' -> 'Paula Stone';
    'Hugh McDonnell, Secretary' -> 'Hugh McDonnell'; 'Amber Shubert and' ->
    'Amber Shubert'.
    """
    if not raw_name:
        return None
    # Hard stop at sentence/clause punctuation first.
    head = re.split(r"[.,;:]", raw_name)[0]
    out: list[str] = []
    for tok in head.split():
        if tok.lower().strip(".,'\u2019") in _BOUNDARY_WORDS:
            break
        out.append(tok)
        if len(out) == 3:
            break
    name = " ".join(out).strip(" .,'-\u2019")
    return name or None


_NON_PERSON_NAME_TOKENS = {
    "county", "infrastructure", "investment", "jobs", "commission", "motor", "vehicle",
    "department", "division", "authority", "university", "college", "district", "association",
    "arkansas", "municipal", "agency", "bureau", "program", "appropriation", "project", "system", "board",
    "good", "morning", "afternoon", "evening", "thank", "members", "committee",
}


def _match_self_intro(text: str) -> tuple[str, int, int] | None:
    """Return (clean_name, match_start, name_end) for a trusted self-intro, else None."""
    if not text or ROLL_CALL_MARKERS.search(text):
        return None
    m = SELF_INTRO_NAME.search(text)
    max_start = INTRO_MAX_START
    if not m or m.start() > max_start:
        m = DIRECT_INTRO_NAME.match(text)
        max_start = DIRECT_INTRO_MAX_START
        if not m or m.start("name") > max_start:
            return None
        match_start = m.start("name")
        name_end = m.end("name")
    else:
        match_start = m.start()
        name_end = m.end()
    name = extract_self_intro_name(m["name"])
    if (
        not name
        or not is_personal_name(name)
        or name.lower() in {"little rock", "state government"}
        or any(t.lower().strip(".,'\u2019") in _NON_PERSON_NAME_TOKENS for t in name.split())
    ):
        return None
    rest = text[name_end:]
    if SELF_INTRO_NAME.search(rest) or _SECOND_PERSON.search(rest):
        return None
    return name, match_start, name_end


def find_self_intro(text: str) -> tuple[str, int] | None:
    """Return (clean_name, match_start) for a TRUSTED self-intro in `text`, else None.

    Require a full name near the opening. Length alone does not imply a blob.
    """
    hit = _match_self_intro(text)
    return (hit[0], hit[1]) if hit else None


_AFFILIATION = re.compile(
    r"(?i:\b(?:with|representing|from|at|of|for)\s+(?:the\s+)?)"
    r"(?P<org>[A-Z][\w'\u2019&-]*(?:\s+(?:[A-Z][\w'\u2019&-]*|of|and|&|the)){0,9})"
)
_TITLE = re.compile(
    r"(?i:^[,.\s]*(?:i(?: am|['\u2019]m)\s+)?(?:here\s+(?:in\s+the\s+capacity\s+)?as\s+)?(?:the\s+)?"
    r"((?:(?:executive|deputy|assistant|associate|chief|general|senior|state)\s+){0,2}"
    r"(?:attorney|director|president|secretary|counsel|commissioner|officer|administrator|CEO|CFO|manager|analyst|lobbyist)))\b"
)


def intro_metadata(text: str) -> dict | None:
    hit = _match_self_intro(text)
    if not hit:
        return None
    name, start, name_end = hit
    tail = text[name_end:name_end + 160]
    title = _TITLE.match(tail)
    org = _AFFILIATION.search(tail)
    return {"stated_name": name, "stated_title": title[1] if title else None,
            "stated_org": org["org"] if org else None, "quote": text[start:start + 240].strip()}


def is_personal_name(name: str) -> bool:
    """A >=2-token capitalized personal name (gate for minting a new external)."""
    toks = [t for t in name.split() if t]
    return len(toks) >= 2 and all(t[:1].isupper() for t in toks)
