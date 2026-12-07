"""Pure pattern + gate helpers for the text-evidence layer (M1). No I/O.

Grounded in real AR transcript samples (see docs/m1-text-evidence-spec.md). The
hard lesson from the adversarial review: AssemblyAI utterances are often
multi-speaker BLOBS (a 'my name is X' can sit deep inside a 3000+ char segment
that names several people), so a self-intro is trusted ONLY when it sits at the
very start of a SHORT, single-turn segment with no second person after it.
"""
from __future__ import annotations

import re

# Form A only. Across 400 real sample lines the 'I am'/'I'm' branch had ZERO
# real name follow-ons (all 'I'm with' / 'I'm the' / 'I'm not'), so it is pure
# false-positive surface and is intentionally excluded from M1.
# IGNORECASE is mandatory: the real lines are sentence-capitalized
# ('My name is Paula Stone', 'Good morning. My name is Hugh McDonnell').
SELF_INTRO_NAME = re.compile(
    r"\bmy name is\s+(?P<name>[A-Z][a-zA-Z.'’-]+(?:\s+[A-Z][a-zA-Z.'’-]+){0,2})",
    re.IGNORECASE,
)

# A self-intro is trusted only if the phrase begins within the first N chars of
# the segment (a speaker naming THEMSELVES opens their turn; a 'my name is'
# buried mid-segment is a different person being quoted/blobbed in).
INTRO_MAX_START = 40
# Single-turn gate: real self-intro openings are short; the multi-speaker blobs
# in the data are 3000-6000+ chars. Anything longer is not one clean turn.
SINGLE_TURN_MAX_LEN = 300

# Truncate a captured name span at the first clause boundary.
_BOUNDARY_WORDS = {
    "and", "with", "the", "from", "of", "i", "i'm", "im", "i've",
    "secretary", "director", "bureau", "department", "division", "office",
    "representing", "on", "for",
}

# A SECOND person introduced in the same segment => it is a blob, not one turn.
_SECOND_PERSON = re.compile(
    r",\s*[A-Z][a-zA-Z.'’-]+\s+[A-Z][a-zA-Z.'’-]+\s*,"  # ", Jessica Moore,"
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
    r"\b(?:senator|representative|rep\.?|sen\.?)\s+(?P<name>[A-Z][a-zA-Z'’.-]+)"
    r"\s*,?\s+you(?:'re| are)\s+recogniz",
    re.IGNORECASE,
)
RECOGNIZE_LEAD = re.compile(
    r"\b(?:the chair )?recogniz\w*\s+(?:senator|representative|rep\.?|sen\.?)\s+"
    r"(?P<name>[A-Z][a-zA-Z'’.-]+)",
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
        if tok.lower().strip(".,'’") in _BOUNDARY_WORDS:
            break
        out.append(tok)
        if len(out) == 3:
            break
    name = " ".join(out).strip(" .,'-’")
    return name or None


def find_self_intro(text: str) -> tuple[str, int] | None:
    """Return (clean_name, match_start) for a TRUSTED self-intro in `text`, else None.

    Applies all three structural gates: phrase near the segment start, short
    single-turn segment, and no second person after the captured name.
    """
    if not text or len(text) > SINGLE_TURN_MAX_LEN:
        return None
    m = SELF_INTRO_NAME.search(text)
    if m is None or m.start() > INTRO_MAX_START:
        return None
    name = extract_self_intro_name(m.group("name"))
    if not name:
        return None
    # Blob guard: a second "my name is" OR a ", First Last," after this name.
    rest = text[m.end():]
    if SELF_INTRO_NAME.search(rest) or _SECOND_PERSON.search(rest):
        return None
    return name, m.start()


def is_personal_name(name: str) -> bool:
    """A >=2-token capitalized personal name (gate for minting a new external)."""
    toks = [t for t in name.split() if t]
    return len(toks) >= 2 and all(t[:1].isupper() for t in toks)
