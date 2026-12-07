"""Cited hearing recaps: the prompt and the citation gate.

specs/core-ai-content.md, Hearing recaps: a short neutral account of what was
taken up, who presented and what was decided. Every sentence cites the
transcript segments it came from; a sentence that cannot be tied to its cited
text is dropped, and when too little survives nothing is stored (no card, no
placeholder).

The gate is deterministic and checks each sentence against the text of the
segments it cites (plus the verified speaker names on those segments and the
hearing title):

- every cited number exists in the numbered transcript (at most 8 per sentence)
- every bill number in the sentence is said in the cited text
- every other number is in the cited text, as digits or as a small number word
- a name after an honorific ("Senator Smith") is grounded as a phrase in the
  cited text
- every other capitalized word is said somewhere in the hearing, or is a
  verified speaker name of a cited segment, a word of the hearing title, or a
  short list of institutional words (House, Senate, Committee...)
- no "Unidentified speaker" labels and no characterized language
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .moments import (
    BILL_WORD_FORMS,
    CHARACTERIZED_TITLE_RE,
    DIGIT_GROUP_RE,
    NUMBER_WORD_RE,
    NUMBER_WORDS,
    bill_said_in_text,
    quantities_grounded,
)
from .transcript import PromptSegment, collapse

PROMPT_VERSION = "recap-2"
MAX_OUTPUT_TOKENS = 1500
MAX_SENTENCES = 8
MAX_CITES_PER_SENTENCE = 8
MAX_SENTENCE_CHARS = 400
# Store a recap only when at least this many sentences survive and at least
# half of what the model wrote survives. Below that the account is too
# fragmentary to show (hide, not degrade).
MIN_KEPT = 2

RECAP_JSON_INSTRUCTION = "\n".join([
    "You are writing a recap of the Arkansas legislative committee hearing above for a busy reader who could not attend.",
    "Write a short, neutral, factual account: what was taken up (bills, rules, agencies, topics), who presented, and what was decided (votes, do-pass, referrals, deferrals, approvals).",
    "",
    "Return ONLY a JSON object (no prose, no markdown fences) with this exact shape:",
    '{"sentences": [{"text": "<one plain sentence>", "segs": [<segment numbers this sentence is based on>]}]}',
    "",
    "Rules (trust is the product, do not loosen):",
    "- 3 to 8 sentences. The first states the most important decision or finding; the rest follow in the order things happened. Fewer is fine if little happened.",
    "- Skip routine procedure: call to order, roll call, approval of minutes, introductions, scheduling, the next meeting date, and adjournment.",
    "- Every sentence cites 1 to 8 segment numbers from the [N] brackets above, the ones that directly support it.",
    "- Say only what the cited segments say. No fabricated names, bill numbers, statistics, vote counts, or outcomes. If something is unclear, leave it out.",
    "- Name a person only when the cited segment's speaker label carries the name, or the name is said in the cited text. Never name an Unidentified speaker; call them a witness, a member or a speaker.",
    "- Write bill numbers the way they are said (for example HB1004 or House Bill 1004).",
    "- Neutral clerk language. Never characterize motives or tone. No adjectives like heated, sharp, tense, emotional, or contentious.",
    "- Plain sentences. No em dashes, no lists, no headings.",
])

# Capitalized words that may appear without being said in the cited text.
INSTITUTIONAL_WORDS = {
    "house", "senate", "committee", "subcommittee", "chair", "chairman", "chairwoman",
    "vice", "co-chair", "cochair", "representative", "representatives", "senator", "senators",
    "rep", "sen", "members", "member", "arkansas", "state", "legislature", "legislative",
    "general", "assembly", "bill", "bills", "resolution", "joint", "interim", "council",
    "department", "agency", "division", "office", "board", "commission", "bureau",
    "research", "audit", "review", "budget", "public", "health", "education", "the",
    "a", "an", "this", "that", "these", "those", "it", "they", "after", "before",
    "during", "later", "then", "next", "finally", "in", "on", "at", "with", "when",
    "testimony", "discussion", "witnesses", "witness", "speakers", "speaker", "one",
    "two", "several", "some", "most", "both", "questions", "another", "lawmakers",
    "legislators", "following", "following,", "also", "there", "no", "its", "his",
    "her", "their", "as", "following.", "mr", "ms", "mrs", "dr", "act", "acts",
    "code", "rule", "rules", "motion", "amendment", "amendments", "agenda", "meeting",
    "hearing", "presentation", "report", "reports", "update", "staff", "for", "of",
    "to", "and", "by", "from", "under", "while", "once", "other", "each", "all",
}

_BILL_IN_SENTENCE_RE = re.compile(
    r"\b(HB|SB|HR|SR|HCR|SCR|HJR|SJR|HMR|SMR)\.?\s*(\d{1,5})\b"
    + "|"
    + r"\b(" + "|".join(v for v in BILL_WORD_FORMS.values()) + r")\s+(?:NO\.?\s*|NUMBER\s*)?(\d{1,5})\b",
    re.I,
)
_WORDS_TO_PREFIX = {
    re.sub(r"\\s\+", " ", v).lower(): k for k, v in BILL_WORD_FORMS.items()
}
_CAP_WORD_RE = re.compile(r"\b[A-Z][a-zA-Z'\-]+\b")
# Capitalized words in a row, middle initials included ("Jane R. Smith").
_NAME_RUN = r"[A-Z][a-zA-Z'\-]+(?:\s+(?:[A-Z]\.?(?=\s+[A-Z])|[A-Z][a-zA-Z'\-]+))*"
_NAME_RUN_RE = re.compile(rf"\b{_NAME_RUN}")
_HONORIFIC_NAME_RE = re.compile(
    rf"\b(Rep\.?|Representative|Sen\.?|Senator|Chairman|Chairwoman|Chair|Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s+({_NAME_RUN})"
)
_HONORIFIC_WORDS = {"rep", "representative", "sen", "senator", "chairman", "chairwoman", "chair", "mr", "ms", "mrs", "dr"}
def _phrase_re(tokens: list[str]) -> str:
    """A run of name words said together, each allowing a possessive or plural."""
    return r"\s+".join(
        re.escape(t[0]) + r"\.?" if re.fullmatch(r"[a-z]\.?", t) else re.escape(t) + r"(?:'s|s)?" for t in tokens
    ) + r"\b"


@dataclass
class RecapMeta:
    proposed: int = 0
    kept: int = 0
    drops: dict[str, int] = field(default_factory=dict)

    def drop(self, reason: str) -> None:
        self.drops[reason] = self.drops.get(reason, 0) + 1

    def line(self) -> str:
        d = ", ".join(f"{k}={v}" for k, v in sorted(self.drops.items()))
        return f"{self.kept}/{self.proposed} kept" + (f" ({d})" if d else "")


def _bills_in(sentence: str) -> list[str]:
    out = []
    for m in _BILL_IN_SENTENCE_RE.finditer(sentence):
        if m.group(1):
            out.append(f"{m.group(1).upper()}{m.group(2)}")
        else:
            words = re.sub(r"\s+", " ", m.group(3)).lower()
            prefix = _WORDS_TO_PREFIX.get(words)
            if prefix:
                out.append(f"{prefix}{m.group(4)}")
    return out


def check_sentence(
    text: str, cited_segs: list[PromptSegment], hearing_title: str, hearing_text: str = ""
) -> str | None:
    """None when the sentence is grounded in its cited segments, else the
    reason it fails. `hearing_text` is the whole transcript, which grounds
    plain capitalized words only. Exposed for tests."""
    text = DIGIT_GROUP_RE.sub("", text)
    cited = DIGIT_GROUP_RE.sub("", " ".join(s.text for s in cited_segs))
    # For names, sources are joined with " | " so a name run never spans two
    # of them. Bills and amounts may run across adjacent cited segments.
    cited_apart = " | ".join(s.text for s in cited_segs)
    names = " | ".join(s.verified_name for s in cited_segs if s.verified_name)
    grounding = f"{cited_apart} | {names} | {hearing_title}".lower()

    if re.search(r"unidentified speaker", text, re.I):
        return "unidentified_label"
    if CHARACTERIZED_TITLE_RE.search(text):
        return "characterized"

    bills = _bills_in(text)
    for bill in bills:
        if not bill_said_in_text(bill, cited):
            return "bill_unsaid"
    without_bills = _BILL_IN_SENTENCE_RE.sub(" ", text)
    if not quantities_grounded(without_bills, cited):
        return "number_unsaid"

    # A sentence never names a speaker of its cited segments whose attribution
    # is unverified (the legacy title police, applied to recaps), unless the
    # name is said in the cited text. The model never sees an unverified name,
    # so a name it writes came from what was said ("I'm Paula Stone, director
    # of..."); the prompt allows exactly that, and refusing it hid most recaps.
    verified = {w for s in cited_segs if s.verified_name for w in s.verified_name.lower().split()}
    for s in cited_segs:
        if not s.police_name:
            continue
        for part in s.police_name.split():
            if len(part) >= 3 and part.lower() not in verified and re.search(
                rf"\b{re.escape(part)}\b", text, re.I
            ) and not re.search(rf"\b{re.escape(part)}\b", cited, re.I):
                return "unverified_speaker_named"

    # A name after an honorific is grounded as a whole: every word belongs to
    # a verified speaker of the cited segments, or honorific and name are said
    # together in the cited text.
    for m in _HONORIFIC_NAME_RE.finditer(text):
        tokens = [re.sub(r"'s$", "", t).lower() for t in m.group(2).split()]
        if any(set(tokens) <= set((s.verified_name or "").lower().split()) for s in cited_segs):
            continue
        hon = m.group(1).rstrip(".").lower()
        forms = {
            "rep": r"rep\.?|representative", "representative": r"rep\.?|representative",
            "sen": r"sen\.?|senator", "senator": r"sen\.?|senator",
        }.get(hon, re.escape(hon) + r"\.?")
        if not re.search(rf"\b(?:{forms})\s+{_phrase_re(tokens)}", cited_apart, re.I):
            return "name_unsaid"

    # Other capitalized words (organizations, programs, places, people named
    # without an honorific) must be said somewhere in the hearing. Cited text
    # alone was too narrow: a company or acronym said ten segments earlier hid
    # whole recaps.
    grounding = f"{grounding} | {hearing_text.lower()}"
    # Two or more such words in a row ("Jane Smith", "Cypress Solar") must be
    # said together, so a name is never assembled from separate mentions.
    for m in _NAME_RUN_RE.finditer(without_bills):
        run: list[str] = []
        for t in [*m.group(0).split(), ""]:
            lt = re.sub(r"'s$", "", t).lower()
            if lt and lt not in INSTITUTIONAL_WORDS and lt not in _HONORIFIC_WORDS and not NUMBER_WORD_RE.fullmatch(lt):
                run.append(lt)
                continue
            if len(run) >= 2 and not re.search(rf"\b{_phrase_re(run)}", grounding):
                return "name_unsaid"
            run = []
    for word in _CAP_WORD_RE.findall(without_bills):
        for part in word.split("-"):
            if not part[:1].isupper():
                continue
            lw = part.lower()
            if lw in INSTITUTIONAL_WORDS or lw in NUMBER_WORDS.values():
                continue
            if re.search(rf"\b{re.escape(lw)}\b", grounding):
                continue
            # Possessives and plurals of a grounded word ("Smith's").
            stem = re.sub(r"(?:'s|s)$", "", lw)
            if stem and re.search(rf"\b{re.escape(stem)}\b", grounding):
                continue
            return "name_unsaid"
    return None


def gate_recap(
    seg_by_num: dict[int, PromptSegment],
    parsed: dict | None,
    hearing_title: str,
) -> tuple[list[dict], RecapMeta]:
    """Gate the model's sentences. Returns the sentences to store (empty when
    the recap should not be shown) and diagnostics."""
    meta = RecapMeta()
    raw_list = parsed.get("sentences") if isinstance(parsed, dict) else None
    if not isinstance(raw_list, list):
        raw_list = []
    meta.proposed = len(raw_list)
    hearing_text = " | ".join(s.text for s in seg_by_num.values())

    kept: list[dict] = []
    for raw in raw_list[: MAX_SENTENCES * 2]:
        if not isinstance(raw, dict):
            meta.drop("malformed")
            continue
        text = collapse(re.sub("\\s*[\u2014\u2013]\\s*", ", ", str(raw.get("text") or "")))
        if not text or len(text) > MAX_SENTENCE_CHARS:
            meta.drop("length")
            continue
        segs_raw = raw.get("segs")
        if not isinstance(segs_raw, list) or not segs_raw or len(segs_raw) > MAX_CITES_PER_SENTENCE:
            meta.drop("citations")
            continue
        nums: list[int] = []
        bad = False
        for v in segs_raw:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) not in seg_by_num:
                bad = True
                break
            if int(v) not in nums:
                nums.append(int(v))
        if bad:
            meta.drop("ghost_citation")
            continue
        nums.sort()
        cited = [seg_by_num[n] for n in nums]
        reason = check_sentence(text, cited, hearing_title, hearing_text)
        if reason:
            meta.drop(reason)
            continue
        kept.append({
            "text": text,
            "citations": [
                {"seg_idx": s.idx, "start_ms": s.start_ms, "end_ms": s.end_ms} for s in cited
            ],
        })
        if len(kept) >= MAX_SENTENCES:
            break

    meta.kept = len(kept)
    if meta.kept < MIN_KEPT or meta.kept * 2 < meta.proposed:
        return [], meta
    return kept, meta


def chapter_outline(chapters: list) -> str:
    """Optional orientation from the chaptering pass, sent after the cached
    transcript. Citations still come only from transcript segments."""
    if not chapters:
        return ""
    lines = []
    for c in chapters:
        mins, secs = divmod(int(c.offset_s or 0), 60)
        lines.append(f"- {mins}:{secs:02d} {collapse(c.label)}")
    return "AGENDA OUTLINE (from automatic chapters, for orientation only; cite transcript segments, never this outline):\n" + "\n".join(lines)
