"""Clip-feed moments: the prompt and the deterministic trust gate.

A faithful port of stategov-app's src/server/moments (prompt.ts + gate.ts,
specs/clip-feed.md). The model only PROPOSES moments as numbered segment
ranges; everything a user could see is rebuilt or verified here from the real
transcript:

- quote: verbatim segment text of the range, never model prose, ending at a
  sentence end within the length cap
- start/end: the real segments' timestamps
- score: below MIN_SCORE never ships
- speaker: named only after verification of every segment of the primary
  identity; otherwise the moment ships unnamed, and a member_remarks moment
  with no verified name is held out entirely
- bill: kept only when the token is actually said in the range; when the
  model gives none, the one bill said in the range fills it
- title: linted against characterized language, and its bills and numbers
  must be said in the range; a failing title is replaced by
  a neutral fallback built from verified fields, or the moment is dropped

One change from the legacy gate: it read raw attribution with a confidence
bar (0.85). The core reads the public transcript, where a name is either
verified or automatic, so the bar becomes "verified only", which is stricter.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from .transcript import PromptSegment, collapse

PROMPT_VERSION = "moments-2"
MAX_QUOTE_CHARS = 600
# A sentence end before this would leave a stub quote ("Thank you.").
MIN_QUOTE_CHARS = 80
# The prompt asks for 0.6 and up on anything worth showing; below that is
# procedure or filler the model was told not to propose.
MIN_SCORE = 0.6
MIN_DURATION_MS = 10_000
MAX_DURATION_MS = 240_000
MAX_OUTPUT_TOKENS = 3000

KINDS = {"bill_discussion", "disposition", "member_remarks", "testimony", "other"}
DISPOSITIONS = {"passed", "failed", "held", "no-vote"}

# Characterized or loaded language a neutral clerk would never use. A title
# matching this never ships. Verbatim from gate.ts.
CHARACTERIZED_TITLE_RE = re.compile(
    r"\b(grill(?:s|ed|ing)?|slam(?:s|med|ming)?|blast(?:s|ed|ing)?|clash(?:es|ed|ing)?|heated|fiery|erupt(?:s|ed|ing)?|explosive|gotcha|destroy(?:s|ed|ing)?|shred(?:s|ded|ding)?|torch(?:es|ed|ing)?|spar(?:s|red|ring)?|showdown|outrage(?:d|ous)?|furious|fury|rage(?:s|d)?|angry|anger|meltdown|humiliat\w*|embarrass\w*|stun(?:s|ned|ning)?|shock(?:s|ed|ing)?|brutal(?:ly)?|savage(?:ly)?|scathing|blister(?:ing)?|eviscerat\w*|demolish(?:es|ed|ing)?|roast(?:s|ed|ing)?|bombshell|explod\w*|smack(?:s|ed|ing)?|attack(?:s|ed|ing)?|tirade|rant(?:s|ed|ing)?|epic|insane|crazy|wild|viral|drama(?:tic)?|chaos|chaotic|disaster|trainwreck|fireworks)\b",
    re.I,
)

# Mock and youth programs never become clips (trust P0). Verbatim from
# stateleg-media-api.ts NON_OFFICIAL_HEARING_RE.
NON_OFFICIAL_HEARING_RE = re.compile(
    r"\b(boys state|girls state|mock (?:legislature|trial|session|congress)|model (?:legislature|congress|government|un|united nations)|youth (?:legislature|in government|assembly)|student congress|moot court|legislative simulation)\b",
    re.I,
)

# The legacy instruction, with "Below is the transcript" turned around: the
# transcript block comes first so both calls share one cached prefix.
MOMENTS_JSON_INSTRUCTION = "\n".join([
    "You are selecting the notable moments of an Arkansas legislative committee hearing for a short-clips feed used by government-affairs professionals, reporters, and engaged citizens.",
    "Above is the speaker-attributed transcript. Each segment is numbered like [12], followed by its start time in the recording.",
    "",
    "Select only moments someone tracking Arkansas policy would stop to watch:",
    "- a decision with consequences: a bill, rule, contract, appropriation, or audit finding is approved, rejected, held, or referred (including to a prosecutor or the Attorney General)",
    "- a contested vote, a failed motion, or a substitute motion",
    "- a disclosure on the record: money, a finding, a problem, a deadline, or a number that matters",
    "- a substantive question from a legislator and the answer to it",
    "- testimony that explains what a bill, rule, or program changes and for whom",
    "Never select routine procedure: call to order, roll call, prayer, pledge, approval of minutes, seating, parking or office assignments, introductions, announcements, scheduling, recesses, adjournment, or an undebated adoption of a report or consent agenda.",
    "Conflict, heat, or embarrassment is NEVER a reason to select a moment.",
    "",
    "Return ONLY a JSON object (no prose, no markdown fences) with this exact shape:",
    "{",
    '  "moments": [',
    "    {",
    "      \"title\": \"<neutral, specific, under 100 chars. Say what the moment IS and what it decided or revealed, with the specific facts said in it (agency, county, amount, bill), like a clerk would. Example: 'Committee refers Lake County drainage district findings to the prosecutor'. NEVER characterize: no grilled, slammed, heated, clash, gotcha, or any loaded word.>\",",
    '      "kind": "bill_discussion | disposition | member_remarks | testimony | other",',
    "      \"bill\": \"<the bill number exactly as spoken in the moment, e.g. 'HB1004', or null>\",",
    '      "disposition": "passed | failed | held | no-vote | null (only when kind is disposition and the outcome is clearly stated)",',
    '      "start_seg": <first segment number of the moment>,',
    '      "end_seg": <last segment number of the moment, inclusive>,',
    '      "score": <0.9 to 1.0 for a contested or consequential decision or a major disclosure; 0.7 to 0.8 for a substantive exchange or testimony with specific facts; 0.6 for a routine but substantive item; below 0.6 for anything else, which is never shown>,',
    '      "why": "<one short internal sentence on why this moment qualifies — never shown to users>"',
    "    }",
    "  ]",
    "}",
    "",
    "Rules (trust is the product, do not loosen):",
    "- At most 8 moments, the best ones; a short hearing usually has 0 to 2. Return an empty list when only procedure happened. Quality over quantity.",
    "- A moment is a CONTIGUOUS run of segments, 20 seconds to 3 minutes long by the start times: one exchange, one testimony passage, one vote sequence. Never longer than 3 minutes.",
    "- Start where a speaker begins the point (the question, the motion, the finding) and end when it is answered or the result is announced, before the next agenda item.",
    "- A vote moment must include the motion or the chair naming what is being voted on, so the clip says what was decided.",
    "- Use ONLY segment numbers that appear in [N] brackets above.",
    "- Do NOT invent anything: no fabricated names, bill numbers, vote counts, or outcomes. If the bill number is not said in the moment, use null.",
    "- If a disposition is not clearly stated, use null.",
    "- Titles must be neutral and descriptive. No adjectives a neutral clerk would not use.",
])


def is_non_official(title: str | None) -> bool:
    return bool(title) and bool(NON_OFFICIAL_HEARING_RE.search(title or ""))


def parse_json_loose(raw: str) -> dict | None:
    """Tolerate prose and markdown fences around the object; None when no
    object parses."""
    stripped = re.sub(r"```$", "", re.sub(r"^```(?:json)?", "", (raw or "").strip(), flags=re.I), flags=re.I).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        out = json.loads(stripped[start:end + 1])
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


_BILL_RE = re.compile(r"^\s*(HB|SB|HR|SR|HCR|SCR|HJR|SJR|HMR|SMR)\s*\.?\s*0*(\d{1,5})\s*$", re.I)

BILL_WORD_FORMS = {
    "HB": r"HOUSE\s+BILL", "SB": r"SENATE\s+BILL",
    "HR": r"HOUSE\s+RESOLUTION", "SR": r"SENATE\s+RESOLUTION",
    "HCR": r"HOUSE\s+CONCURRENT\s+RESOLUTION", "SCR": r"SENATE\s+CONCURRENT\s+RESOLUTION",
    "HJR": r"HOUSE\s+JOINT\s+RESOLUTION", "SJR": r"SENATE\s+JOINT\s+RESOLUTION",
    "HMR": r"HOUSE\s+MEMORIAL\s+RESOLUTION", "SMR": r"SENATE\s+MEMORIAL\s+RESOLUTION",
}


_SPOKEN_BILL_RE = re.compile(
    r"\b(HB|SB|HR|SR|HCR|SCR|HJR|SJR|HMR|SMR)\.?\s*0*(\d{1,5})\b(?!,\d)"
    + "|"
    + r"\b(" + "|".join(BILL_WORD_FORMS.values()) + r")\s+(?:NO\.?\s*|NUMBER\s*)?0*(\d{1,5})\b(?!,\d)",
    re.I,
)
_WORDS_TO_PREFIX = {re.sub(r"\\s\+", " ", v).lower(): k for k, v in BILL_WORD_FORMS.items()}


def bills_said(text: str) -> list[str]:
    """Distinct bill numbers said in the text, in order: 'HB 1004' or 'House
    Bill No. 1004' both give 'HB1004'."""
    out: list[str] = []
    for m in _SPOKEN_BILL_RE.finditer(text or ""):
        if m.group(1):
            bill = f"{m.group(1).upper()}{m.group(2)}"
        else:
            prefix = _WORDS_TO_PREFIX.get(re.sub(r"\s+", " ", m.group(3)).lower())
            if not prefix:
                continue
            bill = f"{prefix}{m.group(4)}"
        if bill not in out:
            out.append(bill)
    return out


def normalize_bill_token(raw: str | None) -> str | None:
    """'hb 1004' / 'HB.1004' / 'Senate Bill 42' to 'HB1004' / 'SB42'; None
    when it is not a bill number."""
    if not raw:
        return None
    m = _BILL_RE.match(raw)
    if m:
        return f"{m.group(1).upper()}{m.group(2)}"
    if _SPOKEN_BILL_RE.fullmatch(raw.strip()):
        spoken = bills_said(raw)
        return spoken[0] if spoken else None
    return None


def bill_said_in_text(bill: str, text: str) -> bool:
    """True when the bill is said in the text, compact ('HB 1004') or spelled
    out ('House Bill No. 1004')."""
    norm = normalize_bill_token(bill)
    if not norm:
        return False
    m = re.match(r"^([A-Z]+)(\d+)$", norm)
    if not m:
        return False
    prefix, num = m.group(1), m.group(2)
    if re.search(rf"\b{prefix}\.?\s*0*{num}\b(?!,\d)", text, re.I):
        return True
    words = BILL_WORD_FORMS.get(prefix)
    if not words:
        return False
    return bool(re.search(rf"\b{words}\s+(?:NO\.?\s*|NUMBER\s*)?0*{num}\b(?!,\d)", text, re.I))


NUMBER_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty",
    70: "seventy", 80: "eighty", 90: "ninety", 100: "hundred",
}
_MULTIPLIERS = {"hundred": 100, "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6,
                "billion": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12}
_SCALE = r"(?:\s+(hundred|thousand|million|billion|trillion)\b|(?<=\d)([KMBT])\b)?"
# Digits with any scale: "$50 million", "$6.7M", "1004", ".5".
_DIGITS_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?|\.\d+)" + _SCALE, re.I)
_TENS = [w for n, w in NUMBER_WORDS.items() if 20 <= n < 100]
_UNITS = [w for n, w in NUMBER_WORDS.items() if 1 <= n < 10]
_SMALL = [w for n, w in NUMBER_WORDS.items() if n < 20]
_WORD_VALUES = {w: n for n, w in NUMBER_WORDS.items()}
# One to ninety-nine in words: "seven", "twenty-nine", "twenty nine".
_BELOW_100 = r"(?:(?:" + "|".join(_TENS) + r")(?:[- ](?:" + "|".join(_UNITS) + r"))?|(?:" + "|".join(_SMALL) + r"))"
NUMBER_WORD_RE = re.compile(_BELOW_100, re.I)
# Numbers written as words, read whole: "twenty-nine" is 29 and "two hundred
# fifty" is 250, never 20, 9 or 50. A hyphenated modifier may follow
# ("three-year").
_WORDS_RE = re.compile(
    rf"\b(?:({_BELOW_100})\s+hundred(?:\s+and)?(?:\s+({_BELOW_100})\b)?|({_BELOW_100}))\b(-(?=[a-z]))?" + _SCALE,
    re.I,
)
# Digit grouping inside a number ("1,004", "1,250K").
DIGIT_GROUP_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def _below_100(words: str | None) -> int:
    return sum(_WORD_VALUES[w] for w in re.split(r"[- ]", words.lower())) if words else 0


def quantities(text: str, counts_only: bool = False) -> set[float]:
    """Every number said in the text as a whole value, its scale applied:
    "$50 million", "$50M" and "fifty million" are all 50000000.
    `counts_only` skips a bare "one" (or "zero"), for AI text: "one" is a
    pronoun as often as a count. With a scale or a modifier it counts."""
    text = DIGIT_GROUP_RE.sub("", text)
    out: set[float] = set()
    for m in _DIGITS_RE.finditer(text):
        out.add(round(float(m.group(1)) * _MULTIPLIERS.get((m.group(2) or m.group(3) or "").lower(), 1), 6))
    for m in _WORDS_RE.finditer(text):
        scale = (m.group(5) or m.group(6) or "").lower()
        if m.group(1):
            value = _below_100(m.group(1)) * 100 + _below_100(m.group(2))
        else:
            value = _below_100(m.group(3))
            if counts_only and value <= 1 and not scale and not m.group(4):
                continue
        out.add(round(value * _MULTIPLIERS.get(scale, 1), 6))
    return out


def quantities_grounded(text: str, source: str) -> bool:
    """True when every number in the text, read whole with its scale, is said
    in the source as the same value."""
    return quantities(text, counts_only=True) <= quantities(source)


def claims_grounded(text: str, range_text: str) -> bool:
    """True when every bill and number in the text is said in the range."""
    text = DIGIT_GROUP_RE.sub("", text)
    range_text = DIGIT_GROUP_RE.sub("", range_text)
    if any(not bill_said_in_text(b, range_text) for b in bills_said(text)):
        return False
    return quantities_grounded(_SPOKEN_BILL_RE.sub(" ", text), range_text)


_SENTENCE_END_RE = re.compile(r"[.?!][\"')\]]?(?=\s)")
# Abbreviations whose period does not end a sentence.
_ABBREV_RE = re.compile(r"\b(?:Sen|Rep|Dr|Mr|Ms|Mrs|No|St|Jr|Sr|Lt|Gov|Dept|Inc|Co|vs)\.$", re.I)


def clip_quote(range_text: str) -> str:
    """The range text up to MAX_QUOTE_CHARS, ending at the last sentence end
    inside the limit, else at the last word boundary. Never cut mid-word."""
    if len(range_text) <= MAX_QUOTE_CHARS:
        return range_text
    head = range_text[: MAX_QUOTE_CHARS + 1]
    ends = [
        m.end() for m in _SENTENCE_END_RE.finditer(head)
        if m.end() <= MAX_QUOTE_CHARS and not _ABBREV_RE.search(head[: m.end()])
    ]
    if ends and ends[-1] >= MIN_QUOTE_CHARS:
        return head[: ends[-1]]
    cut = head.rfind(" ", 0, MAX_QUOTE_CHARS + 1)
    return head[:cut].rstrip() if cut > 0 else head[:MAX_QUOTE_CHARS]


def normalize_title(raw: str) -> str:
    """Swap em and en dashes for commas and collapse whitespace."""
    return collapse(re.sub("\\s*[\u2014\u2013]\\s*", ", ", raw))[:140]


def _identity_passes(segs: list[PromptSegment]) -> bool:
    return all(s.source_method in ("manual", "verified_auto") and s.verified_name for s in segs)


HONORIFIC_RE = r"(?:Rep|Sen|Representative|Senator|Chairman|Chairwoman|Chair)\.?"


def _honorific_forms(h: str) -> list[str]:
    base = h.rstrip(".").lower()
    if base in ("rep", "representative"):
        return [r"rep\.?", "representative"]
    if base in ("sen", "senator"):
        return [r"sen\.?", "senator"]
    return [re.sub(r"\W", r"\\W?", base)]


def police_title_names(title: str, segs: list[PromptSegment], range_text: str) -> str | None:
    """Police range speakers' names inside a model-written title. A mentioned
    speaker must be verified (else None, and the caller falls back); an
    honorific is kept only when the same honorific and name are said in the
    range, otherwise the mention becomes the plain display name."""
    by_name: dict[str, tuple[str, list[PromptSegment]]] = {}
    for s in segs:
        display = (s.verified_name or s.police_name or "").strip()
        if not display:
            continue
        key = display.lower()
        if key not in by_name:
            by_name[key] = (display, [])
        by_name[key][1].append(s)

    out = title
    for display, sp_segs in by_name.values():
        parts = display.split()
        last = parts[-1] if parts else ""
        name_patterns = [re.escape(display)]
        if len(last) >= 3 and last.lower() != display.lower():
            name_patterns.append(re.escape(last))
        names = "|".join(name_patterns)
        mention = re.compile(rf"\b({HONORIFIC_RE}\s+)?({names})\b", re.I)
        m = mention.search(out)
        if not m:
            continue
        if not _identity_passes(sp_segs):
            # Only title policing tolerates brief interjections. Chip verification stays strict.
            durations = [max(0, s.end_ms - s.start_ms) for s in sp_segs]
            unverified = [d for s, d in zip(sp_segs, durations, strict=True) if not _identity_passes([s])]
            if not sum(durations) or any(d >= 3000 for d in unverified) or 5 * sum(unverified) > sum(durations):
                return None
        honorific = (m.group(1) or "").strip()
        if honorific:
            grounded = any(
                re.search(rf"\b{h}\s+(?:{names})\b", range_text, re.I)
                for h in _honorific_forms(honorific)
            )
            if not grounded:
                out = mention.sub(lambda _m, d=display: d, out, count=1)
                continue
        if not honorific and m.group(2).lower() != display.lower():
            out = mention.sub(lambda _m, d=display: d, out, count=1)
    return out


@dataclass
class SpeakerVerdict:
    legislator_id: object = None
    external_speaker_id: object = None
    speaker_confidence: float | None = None
    source_method: str = "unknown"
    name: str | None = None
    gated: bool = False


def resolve_speaker(segs: list[PromptSegment]) -> SpeakerVerdict:
    """Primary identity = the largest share of the range's speech time, and at
    least half of it. Named only when every one of its segments is verified."""
    by_identity: dict[str, tuple[int, list[PromptSegment]]] = {}
    total_ms = 0
    for s in segs:
        ms = max(0, s.end_ms - s.start_ms)
        total_ms += ms
        if s.legislator_id is not None:
            key = f"leg:{s.legislator_id}"
        elif s.external_speaker_id is not None:
            key = f"ext:{s.external_speaker_id}"
        else:
            continue
        acc_ms, acc_segs = by_identity.get(key, (0, []))
        acc_segs.append(s)
        by_identity[key] = (acc_ms + ms, acc_segs)
    if not by_identity or total_ms == 0:
        return SpeakerVerdict()

    primary_key, (primary_ms, primary_segs) = max(by_identity.items(), key=lambda kv: kv[1][0])
    if primary_ms / total_ms < 0.5:
        return SpeakerVerdict()
    if not _identity_passes(primary_segs):
        return SpeakerVerdict(gated=True)
    first = primary_segs[0]
    name = (first.verified_name or "").strip() or None
    if not name:
        return SpeakerVerdict(gated=True)
    return SpeakerVerdict(
        legislator_id=first.legislator_id if primary_key.startswith("leg:") else None,
        external_speaker_id=first.external_speaker_id if primary_key.startswith("ext:") else None,
        speaker_confidence=1.0,
        source_method=first.source_method,
        name=name,
    )


def fallback_title(kind: str, bill: str | None, disposition: str | None, speaker_name: str | None) -> str | None:
    """Neutral title from verified fields only; None when nothing safe fits."""
    if disposition and bill:
        if disposition in ("passed", "failed"):
            return f"Vote on {bill}"
        if disposition == "held":
            return f"{bill} held in committee"
        return f"Committee action on {bill}"
    if kind == "disposition":
        return f"Committee action on {bill}" if bill else None
    if kind == "member_remarks":
        if not speaker_name:
            return None
        return f"{speaker_name} on {bill}" if bill else f"Remarks by {speaker_name}"
    if kind == "testimony":
        if bill and speaker_name:
            return f"{speaker_name}: testimony on {bill}"
        if bill:
            return f"Testimony on {bill}"
        if speaker_name:
            return f"Testimony from {speaker_name}"
        return None
    if kind == "bill_discussion":
        return f"Discussion of {bill}" if bill else None
    return None


@dataclass
class GateMeta:
    proposed: int = 0
    kept: int = 0
    ghost_seg_dropped: int = 0
    span_dropped: int = 0
    score_dropped: int = 0
    overlap_dropped: int = 0
    unnamed_held: int = 0
    title_fallbacks: int = 0
    title_dropped: int = 0
    bills_dropped: int = 0
    speakers_gated: int = 0

    def line(self) -> str:
        parts = [f"{k}={v}" for k, v in self.__dict__.items() if v and k not in ("proposed", "kept")]
        return f"{self.kept}/{self.proposed} kept" + (f" ({', '.join(parts)})" if parts else "")


@dataclass
class GatedMoment:
    start_ms: int
    end_ms: int
    seg_start_idx: int
    seg_end_idx: int
    title: str
    kind: str
    bill: str | None
    disposition: str | None
    quote: str
    legislator_id: object
    external_speaker_id: object
    speaker_confidence: float | None
    source_method: str
    score: float
    why: str | None
    seg_nums: tuple[int, int] = field(default=(0, 0), repr=False)


def _int(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        try:
            f = float(v)
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    return None


def gate_moments(
    seg_by_num: dict[int, PromptSegment],
    parsed: dict | None,
    max_per_hearing: int,
    min_duration_ms: int = MIN_DURATION_MS,
    max_duration_ms: int = MAX_DURATION_MS,
) -> tuple[list[GatedMoment], GateMeta]:
    meta = GateMeta()
    raw_list = parsed.get("moments") if isinstance(parsed, dict) else None
    if not isinstance(raw_list, list):
        raw_list = []
    meta.proposed = len(raw_list)

    candidates: list[GatedMoment] = []
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        # 1. Anchor to real segments; a ghost range never ships.
        a, b = _int(raw.get("start_seg")), _int(raw.get("end_seg"))
        if a is None or b is None:
            meta.ghost_seg_dropped += 1
            continue
        lo, hi = (a, b) if a <= b else (b, a)
        segs: list[PromptSegment] = []
        ghost = False
        for n in range(lo, hi + 1):
            seg = seg_by_num.get(n)
            if seg is None:
                ghost = True
                break
            segs.append(seg)
        if ghost or not segs:
            meta.ghost_seg_dropped += 1
            continue

        # 2. Real span from the real segments; bound the clip length.
        start_ms, end_ms = segs[0].start_ms, segs[-1].end_ms
        dur = end_ms - start_ms
        if dur < min_duration_ms or dur > max_duration_ms:
            meta.span_dropped += 1
            continue

        # 3. Verbatim quote rebuilt from the segments.
        range_text = " ".join(t for t in (collapse(s.text) for s in segs) if t)
        if not range_text:
            meta.ghost_seg_dropped += 1
            continue
        quote = clip_quote(range_text)

        # 4. Enums and score.
        kind_raw = str(raw.get("kind") or "")
        kind = kind_raw if kind_raw in KINDS else "other"
        disp_raw = raw.get("disposition")
        disposition = str(disp_raw) if disp_raw is not None and str(disp_raw) in DISPOSITIONS else None
        try:
            score = float(raw.get("score"))
        except (TypeError, ValueError):
            score = math.nan
        score = min(1.0, max(0.0, score)) if math.isfinite(score) else 0.5
        if score < MIN_SCORE:
            meta.score_dropped += 1
            continue

        # 5. Bill kept only when said in the range. When the model gives none,
        # the one bill said in the range fills it.
        bill_raw = raw.get("bill")
        bill = normalize_bill_token(None if bill_raw is None else str(bill_raw))
        if bill and not bill_said_in_text(bill, range_text):
            bill = None
            meta.bills_dropped += 1
        if bill is None:
            spoken = bills_said(range_text)
            if len(spoken) == 1:
                bill = spoken[0]

        # 6. Verified-speaker gate.
        speaker = resolve_speaker(segs)
        if speaker.gated:
            meta.speakers_gated += 1
        if kind == "member_remarks" and not speaker.name:
            meta.unnamed_held += 1
            continue

        # 7. Neutral-title lint and name police, with a deterministic fallback.
        title = normalize_title(str(raw.get("title") or ""))
        # A title's bills and numbers must be said in the range.
        title_ok = (
            bool(title) and not CHARACTERIZED_TITLE_RE.search(title) and claims_grounded(title, range_text)
        )
        if title_ok:
            policed = police_title_names(title, segs, range_text)
            if policed is None:
                title_ok = False
            else:
                title = normalize_title(policed)
        if not title_ok:
            fb = fallback_title(kind, bill, disposition, speaker.name)
            if not fb:
                meta.title_dropped += 1
                continue
            title = fb
            meta.title_fallbacks += 1

        why_raw = raw.get("why")
        why = (collapse(str(why_raw))[:300] or None) if why_raw is not None else None

        candidates.append(GatedMoment(
            start_ms=start_ms, end_ms=end_ms,
            seg_start_idx=segs[0].idx, seg_end_idx=segs[-1].idx,
            title=title, kind=kind, bill=bill, disposition=disposition, quote=quote,
            legislator_id=speaker.legislator_id,
            external_speaker_id=speaker.external_speaker_id,
            speaker_confidence=speaker.speaker_confidence,
            source_method=speaker.source_method,
            score=score, why=why, seg_nums=(lo, hi),
        ))

    # 8. Overlap dedup: sharing half or more of the smaller range keeps the
    # higher score.
    candidates.sort(key=lambda c: -c.score)
    kept: list[GatedMoment] = []
    for c in candidates:
        clash = False
        for k in kept:
            lo = max(c.seg_nums[0], k.seg_nums[0])
            hi = min(c.seg_nums[1], k.seg_nums[1])
            if hi < lo:
                continue
            smaller = min(c.seg_nums[1] - c.seg_nums[0] + 1, k.seg_nums[1] - k.seg_nums[0] + 1)
            if (hi - lo + 1) / smaller >= 0.5:
                clash = True
                break
        if clash:
            meta.overlap_dropped += 1
            continue
        kept.append(c)

    # 9. Cap to the top N, then present in hearing order.
    capped = sorted(kept[:max_per_hearing], key=lambda c: c.start_ms)
    meta.kept = len(capped)
    return capped, meta
