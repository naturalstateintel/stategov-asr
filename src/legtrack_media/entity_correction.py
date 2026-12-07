"""Entity-correction pass (W3) — post-ASR, DB-resolved proper-noun fixes.

The trust rule (panel: "trust the DB, not the model's spelling"): this pass NEVER
invents or applies a model-suggested spelling. Every replacement is resolved
against a DB/clerk/lexicon source — the legislator roster, the hearing's captured
SLIQ witnesses, or the seeded BLR lexicon. Confidence-gated:

  Tier A (auto-apply): an exact lexicon hit, OR a high + *unique* fuzzy match to a
    roster/witness string. Rewrites ``segment.text`` in place and records the
    provenance in ``segment.text_corrections`` (raw ASR preserved).
  Tier B (queue): an ambiguous / lower-confidence match → an ``entity_review_queue``
    row; ``segment.text`` is left RAW (never silently changed).
  Tier C (skip): no credible candidate → raw ASR stays.

A title plus a surname no member has ("Senator Ross" for Sen. Terry Rice) also
queues the chamber's members whose surname sounds close: review only, never Tier A.

Idempotent: re-running corrects from the preserved ``raw_text`` (not the already-
corrected text) and replaces the hearing's pending queue rows. Fail-isolated: the
orchestrator swallows exceptions so a correction error never breaks ingest.

Fuzzy matching is dependency-free (normalized Levenshtein ratio + last-name token
extraction) — no rapidfuzz, so no new wheel in the deployed image.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import EntityReviewQueue, Hearing, HearingWitness, TranscriptSegment

log = logging.getLogger("media.entity_correction")

# --- confidence gates (the trust enforcement) -------------------------------
TIER_A_MIN = 0.85          # auto-apply only at/above this fuzzy score …
UNIQUE_MARGIN = 0.10       # … AND no rival candidate within this margin
TIER_B_MIN = 0.60          # 0.60–0.84 (or ambiguous) → human review queue
MIN_TOKEN_LEN = 4          # ignore short tokens (too collision-prone)

# Curated garble→canonical map for known ASR proper-noun errors the roster can't
# resolve (acronyms / org shorthands). Exact, case-insensitive; extend as the
# review queue surfaces repeat offenders. DB-sourced canonical forms, not guesses.
LEXICON_CORRECTIONS: dict[str, str] = {
    "cecs": "CACs",          # Children's Advocacy Centers (panel example)
    "cec": "CAC",
    "d c f s": "DCFS",
    "d h s": "DHS",
}


# ---------------------------------------------------------------------------
# Dependency-free fuzzy matching
# ---------------------------------------------------------------------------


def _normalize(s: str) -> str:
    """Lowercase + strip non-alphanumerics for comparison (not for display)."""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(
                min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            )
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """Normalized similarity in [0, 1] — 1.0 is identical (after normalization)."""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return 1.0 - _levenshtein(na, nb) / max(len(na), len(nb))


def _strip_possessive(s: str) -> str:
    """Casefold + drop a trailing possessive ('s / ') for no-op comparison."""
    return re.sub(r"['’]s?$", "", (s or "").strip()).casefold()


# ---------------------------------------------------------------------------
# Lexicon (packaged with the module so it ships in the deployed image)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_lexicon() -> dict[str, Any]:
    """Load the packaged BLR lexicon (agencies/acronyms/officerTitles/properNouns)."""
    path = Path(__file__).parent / "data" / "ar_lexicon.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("entity_correction: lexicon missing/unreadable at %s", path)
        return {}


def _lexicon_canonical_strings(lex: dict[str, Any]) -> list[str]:
    """Flatten the lexicon to a list of canonical display strings to match against."""
    out: list[str] = []
    for a in lex.get("agencies", []):
        if isinstance(a, dict) and a.get("name"):
            out.append(a["name"])
            if a.get("acronym"):
                out.append(a["acronym"])
    for ac in lex.get("acronyms", []):
        if isinstance(ac, dict) and ac.get("abbr"):
            out.append(ac["abbr"])
    out.extend(t for t in lex.get("officerTitles", []) if isinstance(t, str))
    out.extend(p for p in lex.get("properNouns", []) if isinstance(p, str))
    return out


# ---------------------------------------------------------------------------
# Candidate extraction + resolution
# ---------------------------------------------------------------------------

# A proper-noun candidate: a Capitalized word (optionally multi-word) or an
# all-caps acronym. We only ever ACT on one that resolves to a DB source, so the
# extraction can be liberal — but a SINGLE capitalized common word (sentence-initial
# "Thank", "Children", "Will") fuzzy-matches surnames and floods the review queue,
# so single tokens are filtered against a common-word stoplist below.
# Note: no "." in the word class — including it let spans bleed across sentence
# boundaries ("Arkansas. Is" as one span). Acronyms are matched dot-free.
_CAND_RE = re.compile(r"\b[A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+)*\b|\b[A-Z]{2,6}\b")

# Frequent English + domain words that are NOT proper nouns to correct. A garbled
# surname ("Dismank") is not an English word; "Thank"/"Children"/"Arkansas" are.
# Only applied to SINGLE-token candidates (multi-word spans + acronyms pass through).
_COMMON_WORDS: frozenset[str] = frozenset(
    w.casefold()
    for w in (
        # function words / pronouns / auxiliaries
        "the a an and or but if then else when where while because so as of to in into on at by for with from "
        "this that these those there here their they them then than thank thanks have has had having will would "
        "shall should can could may might must do does did done been being are were was is am be it its it's "
        "i'm i've i'll we we're you you're he she his her him hers our ours your yours my mine me us no not yes "
        "some any all each every both few more most other another such only own same own very just also even "
        "about above after again against because before below between down during off out over under up again "
        # frequent content words seen as false positives in hearings
        "children child chair chairman chairwoman member members right rights left page first second third next "
        "last good great well thing things people person time times day days year years today now way ways part "
        "question questions answer comment public welfare labor budget report reports update review meeting "
        "committee committees senate house representative representatives senator governor state states arkansas "
        "department division office director executive general counsel chief officer program programs section "
        "motion second order business agenda minutes session morning afternoon thank-you okay alright please "
        "going want need know think see say said sir madam mister missus doctor please thanks welcome "
    ).split()
)


def _stop_key(token: str) -> str:
    """Casefold + strip a trailing contraction/possessive for the stoplist check."""
    t = re.sub(r"['’](s|re|ve|ll|d|t|m)$", "", token.strip().casefold())
    return t


def extract_candidates(text: str) -> list[tuple[str, int, int]]:
    """Return ``(token, start, end)`` proper-noun spans in feed order.

    Single-token candidates that are common English/domain words are dropped — they
    are not proper nouns to correct and only generate fuzzy false positives. Multi-
    word name spans and all-caps acronyms are kept.
    """
    out: list[tuple[str, int, int]] = []
    for m in _CAND_RE.finditer(text or ""):
        tok = m.group(0)
        if len(_normalize(tok)) < MIN_TOKEN_LEN:
            continue
        # Single capitalized common word → not a proper noun; skip.
        if " " not in tok and not tok.isupper() and _stop_key(tok) in _COMMON_WORDS:
            continue
        out.append((tok, m.start(), m.end()))
    return out


@dataclass
class Resolution:
    replacement: str           # canonical display form (DB/lexicon sourced)
    score: float
    source: str                # 'legislator' | 'witness' | 'lexicon'
    candidate_id: str | None   # legislator UUID when source == 'legislator'
    runner_up: float           # best rival score (for the uniqueness gate)
    all_candidates: list[dict] # for the review-queue row


def _legislator_keys(leg: dict) -> list[str]:
    """Match keys for a legislator: full name + the last-name token."""
    full = (leg.get("full_name") or "").strip()
    keys = [full] if full else []
    toks = full.split()
    if len(toks) > 1:
        keys.append(toks[-1])  # last-name token ("Gonzales Worthen" -> "Worthen")
    return keys


def resolve_against_sources(
    token: str,
    *,
    legislators: list[dict],
    witnesses: list[dict],
    lexicon: dict[str, Any],
) -> Resolution | None:
    """Best DB/lexicon match for ``token``, or None when nothing is credible.

    Sources, highest trust first: an exact curated lexicon correction, then the
    legislator roster (last-name token aware), then the hearing's witnesses, then
    the lexicon's canonical agency/title/proper-noun strings.
    """
    norm = _normalize(token)
    if len(norm) < MIN_TOKEN_LEN:
        return None

    # 1) Exact curated correction (e.g. "CECs" -> "CACs"). Treated as score 1.0.
    fixed = LEXICON_CORRECTIONS.get(token.lower()) or LEXICON_CORRECTIONS.get(norm)
    if fixed is not None and _normalize(fixed) != norm:
        return Resolution(fixed, 1.0, "lexicon", None, 0.0, [{"text": fixed, "source": "lexicon", "score": 1.0}])

    scored: list[tuple[float, str, str, str | None]] = []  # (score, replacement, source, id)
    for leg in legislators:
        lid = leg.get("id")
        for key in _legislator_keys(leg):
            scored.append((similarity(token, key), key, "legislator", lid))
    for w in witnesses:
        name = w.get("name") or ""
        if name:
            scored.append((similarity(token, name), name, "witness", None))
            toks = name.split()
            if len(toks) > 1:
                scored.append((similarity(token, toks[-1]), toks[-1], "witness", None))
        if w.get("org"):
            scored.append((similarity(token, w["org"]), w["org"], "witness", None))
    for s in _lexicon_canonical_strings(lexicon):
        scored.append((similarity(token, s), s, "lexicon", None))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_repl, best_src, best_id = scored[0]
    # Single tokens fuzzy-match the 130+ surname roster too easily ("Kind"->"King"),
    # so hold them to a higher floor; multi-word spans are higher-signal.
    single = " " not in token.strip()
    floor = 0.80 if single else TIER_B_MIN
    if best_score < floor:
        return None
    # A replacement that equals the token (ignoring case/space) is a no-op. NB:
    # compared on the raw strings, not the punctuation-stripped norm — restoring an
    # apostrophe/case ("Childrens" -> "Children's") is a real display correction.
    if best_repl.strip().casefold() == token.strip().casefold():
        return None
    # NEVER strip a possessive: "Lieutenant Governor's"/"Matt Brown's" must not be
    # "corrected" to the non-possessive lexicon/roster form — that corrupts the text.
    if _strip_possessive(best_repl) == _strip_possessive(token):
        return None
    runner_up = next((s for s, repl, _, _ in scored[1:] if _normalize(repl) != _normalize(best_repl)), 0.0)
    cands = [
        {"text": repl, "source": src, "score": round(sc, 3), "id": cid}
        for sc, repl, src, cid in scored[:5]
        if sc >= TIER_B_MIN
    ]
    return Resolution(best_repl, best_score, best_src, best_id, runner_up, cands)


# --- roster-aware candidates for a misheard member name (review only) --------
# ASR can mishear a member's name as a different real word ("Senator Ross, you're
# recognized" for Sen. Terry Rice). String similarity misses it (Ross/Rice score
# 0.25), so a title plus a surname no member has offers the chamber's members
# whose surname starts with the same letter and sounds alike (same Soundex code)
# or is spelled close, closest spelling first. These only ever ADD review-queue
# candidates.
_TITLE_NAME_RE = re.compile(
    r"(?:^|\s)(Senator|Sen\.?|Representative|Rep\.?)\s+((?:[A-Z][a-zA-Z'\u2019-]+\s+)?[A-Z][a-zA-Z'\u2019-]+)$"
)
_TITLE_CHAMBER = {"senator": "S", "sen": "S", "representative": "H", "rep": "H"}
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
ROSTER_SOUND_MIN = 0.5     # spelled-close floor when the Soundex codes differ
ROSTER_SOUND_BONUS = 0.25  # ranking lift for a same-Soundex surname
ROSTER_SOUND_MAX = 3       # candidates offered per misheard name


def _surname(full_name: str) -> str:
    """Last name of a roster full name, skipping a suffix ("Howard Beaty Jr." -> "Beaty")."""
    toks = [t for t in (full_name or "").split() if _normalize(t) not in _NAME_SUFFIXES]
    return toks[-1].rstrip(",") if toks else ""


def _soundex(word: str) -> str:
    """American Soundex code ("Rice" and "Ross" are both R200)."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return ""
    codes = {c: d for d, letters in (("1", "bfpv"), ("2", "cgjkqsxz"), ("3", "dt"),
                                     ("4", "l"), ("5", "mn"), ("6", "r")) for c in letters}
    out, prev = w[0].upper(), codes.get(w[0], "")
    for c in w[1:]:
        d = codes.get(c, "")
        if d and d != prev:
            out += d
        if c not in "hw":  # h and w do not separate equal codes
            prev = d
    return (out + "000")[:4]


def roster_sound_candidates(token: str, legislators: list[dict]) -> list[dict]:
    """Members of the title's chamber whose surname sounds like the one heard.

    Empty unless ``token`` ends in a title plus a name and no word of that name is
    any member's surname (a member's name heard right, or a span that ran on into
    the next word, "Representative Petty All"). A possessive is kept as heard.
    """
    m = _TITLE_NAME_RE.search(token.strip())
    if not m:
        return []
    title, words = m.group(1), m.group(2).split()
    possessive = re.search(r"['\u2019]s?$", words[-1])
    suffix = possessive.group(0) if possessive else ""
    heard = _normalize(_strip_possessive(words[-1]))
    surnames = {_normalize(_surname(leg.get("full_name") or "")) for leg in legislators}
    if len(heard) < 3 or any(_normalize(_strip_possessive(w)) in surnames for w in words):
        return []
    chamber = _TITLE_CHAMBER[title.rstrip(".").lower()]
    scored = []
    for leg in legislators:
        sur = _surname(leg.get("full_name") or "")
        ns = _normalize(sur)
        if leg.get("chamber") != chamber or not ns or ns[0] != heard[0]:
            continue
        ratio, same_sound = similarity(heard, ns), _soundex(heard) == _soundex(ns)
        if same_sound or ratio >= ROSTER_SOUND_MIN:
            scored.append((ratio + ROSTER_SOUND_BONUS * same_sound, ratio, f"{title} {sur}{suffix}", leg))
    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[dict] = []
    for _, ratio, text, leg in scored:
        # The platform roster can list one person twice; offer each name once.
        if len(out) < ROSTER_SOUND_MAX and all(c["name"] != leg.get("full_name") for c in out):
            out.append({"text": text, "source": "roster_sound", "score": round(ratio, 3),
                        "id": leg.get("id"), "name": leg.get("full_name")})
    return out


# --- names said right, and rewrites that are never right (swipe review) ------
# A queued rewrite the transcript should keep as heard. Each rule only ever
# KEEPS the words that were said; none adds a name. Rows they match are left
# out of the review queue (ACTIVE_KEEP_RULES) or resolved, with no text change,
# by `swipe --autoclear-entity --rule ...`, measured and GO'd one rule at a time.
EXACT_ROSTER_RULE = "exact-roster-v1"
KEEP_AS_HEARD = "keep-as-heard-v1"          # an ordinary word turned into a person's name
KEEP_TERMS = "keep-as-heard-terms-v1"       # rewritten into an agency, statute or agenda line
KEEP_OTHER_PERSON = "keep-as-heard-other-person-v1"  # a full name turned into a different person
KEEP_SAME_WORDS = "keep-as-heard-same-words-v1"      # the rewrite only adds or drops words
KEEP_OFFICE = "keep-as-heard-office-v1"     # "Mr. Clerk" is the clerk, not Sen. Clark
KEEP_RULES = (KEEP_AS_HEARD, KEEP_TERMS, KEEP_OTHER_PERSON, KEEP_SAME_WORDS, KEEP_OFFICE)
# Rules that also keep new rows out of the queue. A rule joins only after its
# measured auto-clear is GO'd, so the queue and the clean-up never disagree.
ACTIVE_KEEP_RULES: frozenset[str] = frozenset({EXACT_ROSTER_RULE, *KEEP_RULES})

_TITLED_RE = re.compile(
    r"^(Senator|Sen\.?|Representative|Rep\.?)\s+((?:[A-Z][a-zA-Z'\u2019-]+\s+)?[A-Z][a-zA-Z'\u2019-]+?)(['\u2019]s?)?$")
_TITLE_BEFORE_RE = re.compile(
    r"(?:^|\s)(?:Senator|Sen\.?|Representative|Rep\.?|Mr\.?|Mrs\.?|Ms\.?|Miss|Madam|Dr\.?|Chair|Chairman|"
    r"Chairwoman|Secretary|Director)\s*$")
_PRONOUNS = frozenset({"i", "i'm", "i've", "i'll", "i'd", "i\u2019m", "i\u2019ve", "i\u2019ll", "i\u2019d"})
_HONORIFICS = frozenset({"mr", "mrs", "ms", "miss", "madam", "dr", "a", "b", "c", "the"})
OFFICE_WORDS = frozenset({"clerk", "clerks", "chair", "chairman", "chairwoman", "secretary", "speaker",
                          "governor", "president", "director", "treasurer", "auditor"})


@lru_cache(maxsize=1)
def load_common_words() -> frozenset[str]:
    """Ordinary words, from our own transcripts (data/common_words.txt)."""
    path = Path(__file__).parent / "data" / "common_words.txt"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        log.warning("entity_correction: common word list missing at %s", path)
        return frozenset()
    return frozenset(w.strip() for w in lines if w.strip() and not w.startswith("#"))


def is_common_word(word: str) -> bool:
    w = re.sub(r"['\u2019]s$", "", word.strip()).casefold()
    return w in _PRONOUNS or w in _COMMON_WORDS or w in load_common_words()


def clean_witness_text(s: str) -> str:
    """A witness-list string without agenda debris: a leading "a. ", a trailing
    page number or stray bracket ("Fort Chaffee        118" -> "Fort Chaffee")."""
    s = re.sub(r"^\s*[a-z]\.\s+", "", s or "")
    s = re.sub(r"[\s)\]]*\d*\s*$", "", s)
    return " ".join(s.split())


def _name_words(full: str) -> list[str]:
    return [t for t in re.findall(r"[A-Za-z'\u2019-]+", full or "") if _normalize(t) not in _NAME_SUFFIXES]


def _first_last(full: str) -> tuple[str, str]:
    toks = [t for t in (full or "").replace(",", " ").split()
            if _normalize(t) not in _NAME_SUFFIXES and not re.fullmatch(r"[A-Z]\.?", t)]
    return (toks[0], toks[-1]) if toks else ("", "")


def exact_roster_member(token: str, roster: list[dict]) -> dict | None:
    """The one member a titled name exactly names, or None. "Senator Hill" names
    a member when exactly one senator in the roster has the surname Hill; a first
    name, when said, must match too. Pure."""
    m = _TITLED_RE.match((token or "").strip())
    if not m:
        return None
    chamber = "S" if m.group(1).lower().startswith("sen") else "H"
    words = m.group(2).split()
    hits = []
    for leg in roster:
        if (leg.get("chamber") or "")[:1].upper() != chamber:
            continue
        first, last = _first_last(leg.get("full_name") or "")
        if _normalize(last) == _normalize(words[-1]) and (len(words) == 1 or _normalize(first) == _normalize(words[0])):
            hits.append(leg)
    people = {_normalize(x.get("full_name") or "") for x in hits}
    return hits[0] if len(people) == 1 else None


def hearing_name_words(roster: list[dict], witness_names: list[str]) -> set[str]:
    """Normalized words of every roster member's and listed witness's name."""
    out: set[str] = set()
    for full in [*(leg.get("full_name") or "" for leg in roster), *witness_names]:
        out |= {_normalize(t) for t in _name_words(full) if len(_normalize(t)) >= 3}
    return out


def _sounds_like_a_name(word: str, names: set[str]) -> bool:
    """The heard word is, or could be a misspelling of, a name in this hearing:
    the same word, or the same first letter and Soundex code."""
    w = _normalize(_strip_possessive(word))
    if len(w) < 3:
        return False
    sx = _soundex(w)
    return any(n == w or (n[0] == w[0] and _soundex(n) == sx) for n in names)


def _is_person_candidate(cand: dict, witness_names: list[str]) -> bool:
    if cand.get("source") in ("legislator", "roster_sound"):
        return True
    if cand.get("source") != "witness":
        return False
    t = _normalize(clean_witness_text(cand.get("text") or ""))
    return bool(t) and any(t in (_normalize(n), _normalize((n.split() or [""])[-1])) for n in witness_names if n)


def keep_as_heard_rule(token: str, context: str, candidates: list[dict] | None, *,
                       roster: list[dict], witness_names: list[str], names: set[str] | None = None) -> str | None:
    """Which rule says this queued rewrite should keep the words as heard, or
    None when it is a real question for a reviewer. Pure.

    A titled name ("Senator Dismank") is never kept here: those are the
    misheard member names worth a look, unless the title plus surname already
    is exactly one member (exact-roster-v1).
    """
    cand = (candidates or [{}])[0]
    if cand.get("source") == "roster_sound":
        return None
    if _TITLED_RE.match(token.strip()) or re.match(r"^(Senator|Sen\.?|Representative|Rep\.?)\s", token):
        return EXACT_ROSTER_RULE if exact_roster_member(token, roster) else None
    if not _is_person_candidate(cand, witness_names):
        return KEEP_TERMS
    words = re.findall(r"[A-Za-z'\u2019-]+", token)
    if not words:
        return None
    at = (context or "").find(token)
    title_before = at > 0 and bool(_TITLE_BEFORE_RE.search(context[:at]))
    plain = [w for w in words if _normalize(w) not in _HONORIFICS]
    if len(plain) == 1 and _normalize(plain[0]) in OFFICE_WORDS:
        return KEEP_OFFICE
    if title_before:
        return None  # "Ms. Irby": somebody's name, maybe misheard
    names = names if names is not None else hearing_name_words(roster, witness_names)
    if all(is_common_word(w) for w in words) and not any(_sounds_like_a_name(w, names) for w in words):
        return KEEP_AS_HEARD
    heard = [_normalize(w) for w in words]
    target = [_normalize(w) for w in re.findall(r"[A-Za-z'\u2019-]+", clean_witness_text(cand.get("text") or ""))]
    if heard and target and heard != target and (set(heard) <= set(target) or set(target) <= set(heard)):
        return KEEP_SAME_WORDS
    heard = [w for w in heard if w not in _HONORIFICS]
    target = [w for w in target if w not in _HONORIFICS]
    if (len(heard) >= 2 and len(target) >= 2 and heard[-1] == target[-1] and heard[0] != target[0]
            and not is_common_word(words[0])):
        return KEEP_OTHER_PERSON
    return None


def classify(res: Resolution) -> str:
    """Tier 'A' (auto-apply), 'B' (queue), or 'C' (skip) for a resolution.

    Only three things auto-apply: a curated-exact lexicon correction, a high+unique
    legislator-roster match, or a high+unique witness match. A *fuzzy* lexicon match
    (agency/title/proper-noun) is capped at the review queue — it produced the
    transcript-corrupting cases ("State Treasurer"->"State Treasury") in the dry-run.
    """
    if res.source == "lexicon":
        if res.score >= 0.999:
            return "A"  # exact curated correction (e.g. CECs -> CACs)
        return "B" if res.score >= TIER_B_MIN else "C"
    unique = (res.score - res.runner_up) >= UNIQUE_MARGIN
    if res.score >= TIER_A_MIN and unique:
        return "A"
    if res.score >= TIER_B_MIN:
        return "B"
    return "C"


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


def _replace_token(text: str, token: str, start: int, end: int, replacement: str) -> str:
    """Replace the token at [start, end) if it still matches there, else first hit."""
    if text[start:end] == token:
        return text[:start] + replacement + text[end:]
    return text.replace(token, replacement, 1)


async def apply_corrections(
    hearing: Hearing, db: AsyncSession, *, dry_run: bool = False
) -> dict:
    """Run the entity-correction pass over one hearing's transcript segments.

    Returns a stats dict. Does NOT commit (the orchestrator owns the txn). With
    ``dry_run`` it computes the same stats but writes nothing.
    """
    from .platform import get_legislators

    legislators = await get_legislators()
    juris = getattr(hearing, "jurisdiction", None)
    roster = [leg for leg in legislators if not juris or leg.get("jurisdiction") in (None, juris)]
    lexicon = load_lexicon()
    # Witness strings carry agenda debris ("a. Fort Chaffee   118"); offer the clean text only.
    witnesses = [
        {"name": clean_witness_text(w.name or "") or None, "org": clean_witness_text(w.org or "") or None,
         "title": w.title}
        for w in (
            await db.execute(
                select(HearingWitness).where(HearingWitness.hearing_id == hearing.id)
            )
        ).scalars()
    ]
    segments = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing.id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars()
    )

    # A token a reviewer already decided (swipe review) is never queued again.
    decided = set(
        (
            await db.execute(
                select(EntityReviewQueue.segment_idx, EntityReviewQueue.raw_token).where(
                    EntityReviewQueue.hearing_id == hearing.id,
                    EntityReviewQueue.status != "pending",
                )
            )
        ).all()
    )

    # Idempotent re-run: drop this hearing's pending queue rows first.
    if not dry_run:
        await db.execute(
            delete(EntityReviewQueue).where(
                EntityReviewQueue.hearing_id == hearing.id,
                EntityReviewQueue.status == "pending",
            )
        )

    witness_names = [w["name"] for w in witnesses if w["name"]]
    names = hearing_name_words(roster, witness_names)
    stats = {"segments": len(segments), "auto_applied": 0, "queued": 0, "skipped": 0, "roster_sound": 0,
             "kept_as_heard": 0}
    for seg in segments:
        # Correct from the preserved raw ASR, not an already-corrected value.
        raw = (seg.text_corrections or {}).get("raw_text") if seg.text_corrections else None
        source_text = raw if raw is not None else seg.text
        new_text = source_text
        applied: list[dict] = []
        # Human corrections (swipe review) are re-applied on every run, never dropped.
        human = [c for c in ((seg.text_corrections or {}).get("corrections") or []) if c.get("human")]
        for token, start, end in extract_candidates(source_text):
            res = resolve_against_sources(
                token, legislators=roster, witnesses=witnesses, lexicon=lexicon
            )
            sound = roster_sound_candidates(token, roster)
            if res is None and not sound:
                continue
            tier = classify(res) if res is not None else "C"
            candidates = res.all_candidates if res is not None else []
            if sound and tier != "A":
                # Review only: a misheard member name never auto-applies.
                tier = "B"
                seen = {c["text"] for c in sound}
                candidates = sound + [c for c in candidates if c["text"] not in seen]
                stats["roster_sound"] += 1
            if tier == "A":
                # recompute offsets against the evolving new_text
                idx = new_text.find(token)
                if idx >= 0:
                    new_text = _replace_token(new_text, token, idx, idx + len(token), res.replacement)
                applied.append({
                    "token": token, "replacement": res.replacement, "source": res.source,
                    "match_score": round(res.score, 3), "candidate_id": res.candidate_id,
                    "auto_applied": True,
                })
                stats["auto_applied"] += 1
            elif tier == "B" and ((seg.idx, token) in decided or any(c["token"] == token for c in human)):
                stats["skipped"] += 1
            elif tier == "B":
                context = source_text[max(0, start - 50):end + 50]
                if keep_as_heard_rule(token, context, candidates, roster=roster,
                                      witness_names=witness_names, names=names) in ACTIVE_KEEP_RULES:
                    # Said right, or a rewrite a GO'd rule says is never right: no card.
                    stats["kept_as_heard"] += 1
                    continue
                stats["queued"] += 1
                if not dry_run:
                    db.add(EntityReviewQueue(
                        hearing_id=hearing.id, segment_idx=seg.idx, raw_token=token,
                        context=context, candidates=candidates,
                        status="pending",
                    ))
            else:
                stats["skipped"] += 1

        for c in human:
            idx = new_text.find(c["token"])
            if idx >= 0:
                new_text = _replace_token(new_text, c["token"], idx, idx + len(c["token"]), c["replacement"])
                applied.append(c)

        if applied or (raw is not None and new_text != source_text):
            corr = {
                "raw_text": source_text,
                "corrected_text": new_text,
                "status": "corrected" if applied else "no_change",
                "corrections": applied,
            }
            if not dry_run:
                seg.text = new_text
                seg.text_corrections = corr
    return stats
