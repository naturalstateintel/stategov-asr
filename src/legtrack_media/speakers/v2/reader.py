"""LLM transcript reader (speaker-ID v2).

An LLM reads the diarized transcript the way a person would and says who speaks
which turn, citing the words that prove it. Text only: no audio and no voice
vectors ever go to the model provider.

Every claim is checked before use (`verify`):
  - the quoted cue must appear verbatim (case/punctuation-insensitive) in the
    cited turn, and the cited turn must be within 2 turns of the claimed one;
  - the claimed person's surname (or first name) must appear in the cue;
  - a legislator name must resolve to exactly one member of the jurisdiction;
  - any other name must come from the hearing's witness list, a known external
    speaker, or be a full first+last name spoken in the cue itself.
Claims that fail any check are dropped and counted. Port of research
speaker-id/voice2/bin/llm_reader.py.
"""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ...config import get_settings

log = logging.getLogger("media.speaker_v2.reader")

CHUNK, OVERLAP = 350, 25
MAX_CUE_DISTANCE = 2

PROMPT = """You are reading part of the transcript of a state legislative committee hearing.
Each line is one diarized turn: [turn number] speaker-label start-time (duration): text.
Speaker labels come from automatic diarization and are often wrong: one label can mix
several people, and one person can get several labels. Do not trust labels.

Your job: name the speaker of a turn ONLY when the words of the transcript make it
explicit. Valid cues, for example:
- self-introduction: "I'm Jane Doe with the Department of X" -> that turn is Jane Doe
- recognition: chair says "Senator Smith, you're recognized" -> the next substantive
  turn is Senator Smith
- direct address answered: "Director Pulley, can you ..." -> the reply turn is Pulley
- thanks after speaking: a turn starting "Thank you, Representative Lee" right after
  a member asked something -> the previous turn is Representative Lee
- the chair calling the meeting to order / "the chair recognizes" -> that turn is the
  presiding member only if their name is stated in this excerpt
Never infer identity from topic, tone, gender, or a role alone. If unsure, leave it out.
Precision matters far more than coverage: one wrong name is worse than ten omissions.

Hearing: {title} ({date})
Members of the legislature (title and full name), committee members first:
{members}
Listed witnesses for this hearing (may be incomplete or misspelled):
{wit}

Transcript excerpt:
{lines}

Answer with JSON only: {{"turns": [{{"turn": <int>, "name": "<full name as listed, or as spoken in a self-introduction>", "role": "legislator" | "witness" | "staff" | "other", "cue_turn": <int>, "cue": "<exact words from cue_turn, 4 to 20 words>"}}]}}"""

TITLES = {"mr", "ms", "mrs", "dr", "miss", "director", "secretary", "chief", "major", "commissioner", "senator",
          "representative", "rep", "sen", "chair", "chairman", "madam", "judge", "mayor", "sheriff", "pastor",
          "reverend", "rev", "father", "ranger", "recorder", "colonel", "captain", "sergeant", "lieutenant",
          "superintendent", "president", "vice", "deputy", "general", "attorney", "officer", "trooper"}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_LEG_TITLES = {"sen", "senator", "rep", "representative", "chair", "chairman", "dr", "mr", "ms", "mrs"}


@dataclass(frozen=True)
class Identity:
    key: str                      # 'leg:<uuid>' | 'ext:<normalized name>'
    display_name: str
    legislator_id: str | None = None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", (s or "").lower().replace("\u2019", "'"))).strip()


def _name_toks(name: str, drop: set[str]) -> list[str]:
    return [t for t in _norm(name).split() if t not in drop and t not in SUFFIXES]


def leg_identity(r: dict) -> Identity:
    return Identity(f"leg:{r['id']}", r["full_name"].strip(), str(r["id"]))


def ext_identity(display: str) -> Identity:
    return Identity("ext:" + " ".join(_name_toks(display, TITLES)), display)


def same_person(a: str, b: str) -> bool:
    """Research `_same`: first initials agree and surnames are close."""
    na = re.sub(r"[^a-z ]", "", a.lower().replace("dr.", "")).split()
    nb = re.sub(r"[^a-z ]", "", b.lower().replace("dr.", "")).split()
    return bool(na and nb) and na[0][0] == nb[0][0] and difflib.SequenceMatcher(None, na[-1], nb[-1]).ratio() >= 0.75


def _leg_names(r: dict) -> tuple[str, set[str], str]:
    """(first name, surname forms, longest surname) for a roster row. Uses
    first_name/last_name when present, else splits full_name: the first token is
    the given-name part (its first non-initial word counts as the first name) and the remaining non-initial tokens the surname, so "Megan
    Gonzales Worthen" gives {"gonzales worthen", "worthen"}; suffixes are dropped."""
    if r.get("last_name"):
        sur = _name_toks(r["last_name"], set())
        ft = _name_toks(r.get("first_name") or "", set())
    else:
        t = _name_toks(r.get("full_name") or "", set())
        ft, sur = t[:1], [x for x in t[1:] if len(x) > 1] or t[1:]
    # "R. Scott" goes by Scott: the first given name that is not an initial
    first = next((x for x in ft if len(x) > 1), ft[0] if ft else "")
    if not sur:
        return first, set(), ""
    return first, {" ".join(sur), sur[-1]}, " ".join(sur)


def resolve_leg(name: str, legs: list[dict]) -> dict | None:
    """The one jurisdiction legislator this name can be, or None (ambiguous refuses).
    Handles multi-word surnames ("Gonzales Worthen", "Hickey, Jr"), and a two-word
    surname spoken without a first name with a one-letter slip ("Rep. Gonzalez Worthen")."""
    toks = [t for t in re.split(r"[\s.,]+", name) if t and _norm(t) not in _LEG_TITLES | SUFFIXES]
    if not toks:
        return None
    given = [_norm(t) for t in toks[:-1]]
    last, first = _norm(toks[-1]), next((t for t in given if len(t) > 1), given[0] if given else "")
    names = [(r, *_leg_names(r)) for r in legs]

    def first_ok(rf: str, first: str) -> bool:
        return not first or rf.startswith(first[:3]) or first.startswith(rf[:3])

    c = [r for r, rf, sur, _ in names if last in sur and first_ok(rf, first)]
    if not c and len(toks) >= 2:
        two = _norm(" ".join(toks[-2:]))
        first = _norm(toks[0]) if len(toks) > 2 else ""
        c = [r for r, rf, _sur, full in names if len(full.split()) >= 2
             and difflib.SequenceMatcher(None, full, two).ratio() >= 0.9 and first_ok(rf, first)]
    return c[0] if len({str(r["id"]) for r in c}) == 1 else None


def surname_only_ambiguous(r: dict, cue: str, legs: list[dict]) -> bool:
    """True unless the cue's own words name this legislator uniquely. The reader
    sees the roster and fills in a first name ("Representative Richardson" becomes
    "Jay Richardson"), so a unique resolution of its claim can hide an ambiguous
    surname, which must refuse. The cue's surname plus up to two words before it
    must resolve to the same person; a chamber title right before the surname
    limits the pool to that chamber."""
    _first, _sur, full = _leg_names(r)
    if not full:
        return False
    words = _norm(cue).split()
    last = full.split()[-1]
    for k, w in enumerate(words):
        if w != last:
            continue
        pool = legs
        if k and words[k - 1] in ("senator", "sen", "representative", "rep"):
            want = "s" if words[k - 1].startswith("sen") else "h"
            pool = [x for x in legs if str(x.get("chamber") or "").lower().startswith(want)] or legs
        for back in (2, 1, 0):
            if k - back < 0:
                continue
            got = resolve_leg(" ".join(words[k - back:k + 1]), pool)
            if got is not None and str(got["id"]) == str(r["id"]):
                return False
    return True


def name_in_cue(name: str, cue: str) -> bool:
    """The cue must contain the claimed person's surname (or first name)."""
    toks = _name_toks(name, TITLES)
    c = set(_norm(cue).split())
    return bool(toks) and (toks[-1] in c or toks[0] in c)


_ADDR_THEN_SELF = re.compile(
    r"\b(?:representative|rep\.?|senator|sen\.?|chair(?:man|woman)?|madam chair|mr\.? chair(?:man)?)\s+"
    r"[a-z][\w'\-]+(?:\s+[a-z][\w'\-]+)?\s*[,.]?\s+(?:i|i'm|i'd|i've|i'll|may i|can i|could i|we)\b", re.I)


def addresses_then_speaks(cue: str, name: str) -> bool:
    """'Representative Dalby, I just have a quick question' is the speaker addressing
    Dalby (usually the chair) before speaking; it names who is spoken TO, not who
    speaks next. Diarization often leaves that phrase at the tail of the previous turn."""
    m = _ADDR_THEN_SELF.search(cue)
    return bool(m) and name_in_cue(name, m.group(0))


def _fuzzy(toks: list[str], pool: list[str], sur_min: float) -> str | None:
    """Unique pool name whose surname is close to toks[-1] (and first name agrees, if given)."""
    hits = []
    for w in pool:
        wt = [t for t in _norm(w).split() if t not in TITLES]
        if not wt:
            continue
        if difflib.SequenceMatcher(None, wt[-1], toks[-1]).ratio() < sur_min:
            continue
        if len(toks) > 1 and not (
            wt[0][:3] == toks[0][:3] or difflib.SequenceMatcher(None, wt[0], toks[0]).ratio() >= 0.75
        ):
            continue
        hits.append(w)
    return hits[0] if len(set(hits)) == 1 else None


def resolve_ext(name: str, witnesses: list[str], cue: str, known: list[str]) -> str | None:
    """Witness list first (spelling there wins), then externals named in other hearings,
    then a full name spoken in the cue itself."""
    toks = [t for t in _norm(name).split() if t not in TITLES]
    if not toks:
        return None
    w = _fuzzy(toks, witnesses, 0.7 if len(toks) > 1 else 1.0)
    if w:
        return w
    if len(toks) >= 2:
        w = _fuzzy(toks, known, 0.85)
        if w:
            return w
        if " ".join(toks) in _norm(cue):
            return " ".join(t.capitalize() for t in toks)
    return None


def verify(
    claims: list[dict],
    turns: list[Any],
    legislators: list[dict],
    witnesses: list[str],
    known_externals: list[str],
    *, conflicts: set[int] | None = None,
) -> tuple[dict[int, dict], dict[str, int]]:
    """Check each raw claim against the transcript. `turns` are the hearing's segments
    in order (objects with .idx/.text). Returns (segment idx -> accepted claim with
    an `identity`, dropped-reason counts). A turn claimed for two different people
    is dropped."""
    pos = {int(s.idx): p for p, s in enumerate(turns)}
    ok: dict[int, dict] = {}
    bad: dict[str, int] = defaultdict(int)
    for c in claims:
        try:
            i, j, name, cue = int(c["turn"]), int(c["cue_turn"]), str(c["name"]), str(c["cue"])
        except Exception:
            bad["malformed"] += 1
            continue
        if i not in pos or j not in pos or abs(pos[i] - pos[j]) > MAX_CUE_DISTANCE:
            bad["cue_far"] += 1
            continue
        if len(_norm(cue).split()) < 3 or _norm(cue) not in _norm(turns[pos[j]].text or ""):
            bad["cue_not_found"] += 1
            continue
        if not name_in_cue(name, cue):
            bad["name_not_in_cue"] += 1
            continue
        if j != i and addresses_then_speaks(cue, name):
            bad["address_then_self"] += 1
            continue
        ident = None
        if c.get("role") == "legislator":
            r = resolve_leg(name, legislators)
            if r is not None and surname_only_ambiguous(r, cue, legislators):
                bad["ambiguous_surname"] += 1
                continue
            ident = leg_identity(r) if r else None
        else:
            n = resolve_ext(name, witnesses, cue, known_externals)
            ident = ext_identity(n) if n else None
        if ident is None:
            bad["unresolved"] += 1
            continue
        if i in ok and ok[i]["identity"].key != ident.key:
            ok[i]["conflict"] = True
            continue
        ok.setdefault(i, {"identity": ident, "role": c.get("role"), "cue_turn": j, "cue": cue})
    conflicted = [i for i, v in ok.items() if v.get("conflict")]
    for i in conflicted:
        del ok[i]
    if conflicts is not None:
        conflicts.update(conflicted)
    if conflicted:
        bad["conflict"] += len(conflicted)
    return ok, dict(bad)


def _chamber_title(r: dict) -> str:
    return "Sen." if str(r.get("chamber") or "").lower().startswith("s") else "Rep."


def _lines(turns: list[Any]) -> list[str]:
    lines = []
    for s in turns:
        st = int(s.start_ms)
        lines.append(f"[{s.idx}] {s.diarization_label or '?'} {st // 60000}:{st // 1000 % 60:02d} "
                     f"({(int(s.end_ms) - st) / 1000:.0f}s): {s.text or ''}")
    return lines


def _prompt_maker(hearing: Any, legislators: list[dict], committee_ids: set[str], witnesses: list[dict]):
    t = lambda r: f"{_chamber_title(r)} {r['full_name']}"  # noqa: E731
    members = ([t(r) for r in legislators if str(r["id"]) in committee_ids] + ["--"]
               + [t(r) for r in legislators if str(r["id"]) not in committee_ids])
    wl = "\n".join(
        f"- {w['name']}" + (f", {w['title']}" if w.get("title") else "") + (f", {w['org']}" if w.get("org") else "")
        for w in witnesses
    ) or "(none listed)"

    def make(lines: list[str]) -> str:
        return PROMPT.format(title=getattr(hearing, "title", None) or "", date=getattr(hearing, "date", None) or "",
                             members="; ".join(members), wit=wl, lines="\n".join(lines))
    return make


def _chunks(n: int) -> list[tuple[int, int]]:
    out = []
    for s in range(0, n, CHUNK - OVERLAP):
        out.append((s, min(n, s + CHUNK)))
        if s + CHUNK >= n:
            break
    return out


def build_prompts(hearing: Any, turns: list[Any], legislators: list[dict],
                  committee_ids: set[str], witnesses: list[dict]) -> list[str]:
    """One prompt per CHUNK-turn window (OVERLAP turns shared between windows)."""
    make = _prompt_maker(hearing, legislators, committee_ids, witnesses)
    lines = _lines(turns)
    return [make(lines[a:b]) for a, b in _chunks(len(lines))]


# Long chunks lose their tail: on a 300-turn chunk the reader often stops making
# claims well before the end (research: +1.2 points of truth named, no new wrongs,
# from re-reading those tails). A chunk of at least TAIL_MIN turns whose last
# claim sits before TAIL_FRAC of the way through gets its remainder re-read in
# TAIL_CHUNK-turn pieces.
TAIL_MIN, TAIL_FRAC, TAIL_CHUNK = 150, 0.6, 100


async def read_hearing_claims(hearing: Any, turns: list[Any], legislators: list[dict], committee_ids: set[str],
                              witnesses: list[dict], complete=None) -> tuple[list[dict], dict]:
    """read_claims over the CHUNK windows, plus the tail re-read above."""
    make = _prompt_maker(hearing, legislators, committee_ids, witnesses)
    lines = _lines(turns)
    idx = [int(s.idx) for s in turns]
    spans = _chunks(len(lines))
    claims, st = await read_claims([make(lines[a:b]) for a, b in spans], complete, per_prompt=True)
    tails = []
    for (a, b), got in zip(spans, st.pop("per_prompt"), strict=True):
        # A chunk that failed outright (usually a truncated reply) is re-read
        # whole, in the same short pieces as a tail.
        if got is None:
            last = -1
        elif b - a < TAIL_MIN:
            continue
        else:
            pos = {i: k for k, i in enumerate(idx[a:b])}
            last = max((pos[c["turn"]] for c in got if isinstance(c.get("turn"), int) and c["turn"] in pos),
                       default=-1)
        if got is None or last < TAIL_FRAC * (b - a):
            start = a + last + 1
            tails += [(s, min(b, s + TAIL_CHUNK)) for s in range(start, b, TAIL_CHUNK - OVERLAP // 2)
                      if min(b, s + TAIL_CHUNK) - s >= 10]
    if tails:
        extra, st2 = await read_claims([make(lines[a:b]) for a, b in tails], complete)
        claims += extra
        st["tail_chunks"] = len(tails)
        st["tail_failed"] = st2["chunks_failed"]
        st["claims"] = len(claims)
        for k, v in st2["usage"].items():
            st["usage"][k] = st["usage"].get(k, 0) + v
    return claims, st


class ReaderUnavailableError(Exception):
    """The reader service cannot answer at all (usage cap, sustained rate limit).
    Not a failed chunk: it stops the hearing, so nothing is written from a read
    that never happened."""


def _backend(s: Any) -> str:
    return getattr(s, "speaker_v2_reader", "openrouter")


def reader_label(s: Any) -> str:
    """The reader backend and model, for telemetry."""
    if _backend(s) == "claude_cli":
        return f"claude_cli:{s.speaker_v2_claude_model}"
    return s.speaker_v2_llm_model


def _api_key(s: Any) -> str:
    """Speaker naming's own OpenRouter key (OPENROUTER_SPEAKERS_API_KEY), else the shared one."""
    return getattr(s, "openrouter_speakers_api_key", "") or s.openrouter_api_key


def reader_enabled(s: Any) -> bool:
    return _backend(s) == "claude_cli" or bool(_api_key(s))


async def _complete(prompt: str) -> tuple[dict, dict]:
    """One reader call through the configured backend (settings.speaker_v2_reader)."""
    if _backend(get_settings()) == "claude_cli":
        return await _complete_claude_cli(prompt)
    return await _complete_openrouter(prompt)


CLI_SYSTEM = "You are a careful reader of legislative hearing transcripts. Reply with JSON only."
# A usage cap does not lift in minutes: stop and report. Rate limits and
# overload are retried with backoff first.
_CAPPED = re.compile(r"usage limit|hit your limit|limit reached|out of (extra )?usage|credit", re.I)
_BUSY = re.compile(r"rate limit|too many requests|overloaded|429|529", re.I)
CLI_TIMEOUT_S = 900
CLI_BACKOFF_S = (60, 120, 300, 600)


def _parse_cli(out: bytes) -> tuple[dict, dict]:
    """`claude -p --output-format json` stdout -> (reply JSON, usage). Raises
    ReaderUnavailableError for a usage cap, RuntimeError('busy') for a rate limit."""
    d = json.loads(out)
    txt = d.get("result") or ""
    if d.get("is_error") or d.get("subtype") != "success":
        status = d.get("api_error_status")
        if _CAPPED.search(txt):
            raise ReaderUnavailableError(f"claude_cli usage cap: {txt[:200]}")
        if status in (429, 529) or _BUSY.search(txt):
            raise RuntimeError("busy")
        raise RuntimeError(f"claude_cli error {status}: {txt[:200]}")
    m = re.search(r"\{.*\}", txt, re.S)
    if m is None:
        raise ValueError("no JSON object in reply")
    u = d.get("usage") or {}
    pin = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + \
        int(u.get("cache_read_input_tokens") or 0)
    pout = int(u.get("output_tokens") or 0)
    return json.loads(m.group(0)), {"prompt_tokens": pin, "completion_tokens": pout, "total_tokens": pin + pout}


async def _complete_claude_cli(prompt: str) -> tuple[dict, dict]:
    """One headless `claude -p` call: no tools, no settings, MCP or session files,
    run from an empty directory. For backfills on our own machines only."""
    s = get_settings()
    if os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("RAILWAY_PROJECT_ID"):
        raise ReaderUnavailableError("claude_cli reader is for local backfills, not Railway")
    cmd = [s.speaker_v2_claude_bin, "-p", "--model", s.speaker_v2_claude_model, "--system-prompt", CLI_SYSTEM,
           "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "json"]
    err: Exception | None = None
    busy = 0
    tries = 0
    with tempfile.TemporaryDirectory(prefix="sv2-reader-") as cwd:
        while tries < 3:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd, cwd=cwd, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                try:
                    out, _ = await asyncio.wait_for(proc.communicate(prompt.encode()), CLI_TIMEOUT_S)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise
                return _parse_cli(out)
            except ReaderUnavailableError:
                raise
            except Exception as e:
                err = e
                if str(e) == "busy":
                    if busy >= len(CLI_BACKOFF_S):
                        raise ReaderUnavailableError("claude_cli still rate limited after backoff") from e
                    log.warning("  speaker_v2 reader: claude_cli rate limited, waiting %ss", CLI_BACKOFF_S[busy])
                    await asyncio.sleep(CLI_BACKOFF_S[busy])
                    busy += 1
                    continue
                tries += 1
                await asyncio.sleep(5 * tries)
    assert err is not None
    raise err


async def _complete_openrouter(prompt: str) -> tuple[dict, dict]:
    """One OpenRouter call (JSON mode). Retries transient errors."""
    from openai import AsyncOpenAI

    settings = get_settings()
    client = AsyncOpenAI(base_url=settings.openrouter_base_url, api_key=_api_key(settings))
    err: Exception | None = None
    for attempt in range(3):
        try:
            resp = await client.chat.completions.create(
                model=settings.speaker_v2_llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=8000, response_format={"type": "json_object"},
                extra_body={"provider": {"data_collection": "deny"}},
            )
            txt = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            if m is None:
                raise ValueError("no JSON object in reply")
            usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
            return json.loads(m.group(0)), usage
        except Exception as e:
            err = e
            await asyncio.sleep(5 * (attempt + 1))
    assert err is not None
    raise err


async def read_claims(prompts: list[str], complete=None, per_prompt: bool = False) -> tuple[list[dict], dict]:
    """Raw claims for all chunks plus usage/telemetry. A failed chunk is skipped
    (one bad chunk must not sink the hearing). `complete` is injectable for tests.
    per_prompt=True adds st["per_prompt"]: each prompt's claims, None if it failed."""
    complete = complete or _complete
    claims: list[dict] = []
    usage: dict[str, int] = defaultdict(int)
    failed = 0
    each: list[list[dict] | None] = []
    for p in prompts:
        try:
            d, u = await complete(p)
        except ReaderUnavailableError:
            raise
        except Exception as e:
            failed += 1
            each.append(None)
            log.warning("  speaker_v2 reader: chunk failed (%s)", type(e).__name__)
            continue
        for k, v in (u or {}).items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                usage[k] += int(v)
        turns = d.get("turns") if isinstance(d, dict) else None
        got = [c for c in turns if isinstance(c, dict)] if isinstance(turns, list) else []
        claims += got
        each.append(got)
    st = {"chunks": len(prompts), "chunks_failed": failed, "claims": len(claims),
          "usage": {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens") if k in usage}}
    if per_prompt:
        st["per_prompt"] = each
    return claims, st
