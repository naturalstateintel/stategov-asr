"""Join numbers the local ASR split with a space ("$104 ,026", "$1 .1 million", "27 %").

faster-whisper starts a new word at every punctuation token, and the local
transcriber (scripts/local_asr/transcribe_turns.py) joined its words with
spaces, so local transcripts read "$104 ,026" where AssemblyAI writes
"$104,026". The transcriber glues the pieces since 2026-10-26; this repairs the
hearings written before that.

The repair only removes a space between a digit and a following ",ddd", ".d" or
"%" (`--kind numbers`, the default), or before a hyphen, apostrophe or ampersand
piece such as "two -year", "ma 'am", "DF &A" (`--kind words`). Nothing else in
the text changes. It touches local hearings only
(post_processing_flags.transcription.provider = "local"; AssemblyAI text has no
such splits), never a segment with text_corrections, and never speaker columns.

`--kind thousands` puts the comma back in a number whisper wrote with a space
("551 000" for "551,000"), in every hearing (AssemblyAI has a few too). It only
does so where `thousands_spaces` says the two groups are one number: the second
is exactly 3 digits and the first 1-3, the last is "000" or money words sit
nearby, and no id word (section, bill, page...) comes just before. The rest
("Senate Bill 2020 643", "45 331") is counted as left alone.
Per segment it joins the same pieces in `words` (so text still equals the
joined words, which segment repair relies on), the turn text built from it, and
a moment quote cut from it. Every change is written to a JSONL undo log first;
`--undo` puts the old values back where the row still holds the repaired text.
Changed text gets a new sha, so the semantic indexer re-embeds it by itself.

    python -m legtrack_media.split_numbers                    # dry run: counts + sample
    python -m legtrack_media.split_numbers --apply --log FILE
    python -m legtrack_media.split_numbers --kind words --apply --log FILE
    python -m legtrack_media.split_numbers --undo FILE
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from pathlib import Path

from sqlalchemy import text

from .db import session_scope

log = logging.getLogger("media.split_numbers")

# Per kind: the space to drop, and a Postgres regex that finds the rows holding one.
KINDS = {
    # A space between a digit and ",ddd" / ".d" / "%".
    "numbers": (re.compile(r"(?<=\d) (?=[.,]\d|%)"), r"\d (,\d|\.\d|%)"),
    # A space before a hyphen, apostrophe or ampersand piece: "two -year", "ma 'am", "DF &A".
    # It would also join an opening quote ("said 'no'"), which local whisper text
    # never has: on 2026-10-26 every such match in it was a compound or ma'am,
    # y'all, O'Neill, o'clock. Check a dry run before using it on other text.
    "words": (re.compile(r"(?<=\w) (?=[-'&]\w)"), r"\w [-'&]\w"),
}
SPLIT = KINDS["numbers"][0]

# --kind thousands. Kept in step with group_thousands in scripts/local_asr/transcribe_turns.py.
THOUSANDS = re.compile(r"(?<![\d,.])(\$?\d{1,3})((?: \d{3})+)(?!\d|,\d)")
MONEY = re.compile(r"\$|dollar|million|billion|thousand|salar|\bpa(?:y|id|ying)\b|receiv|balance|appropriat"
                   r"|\bfund|cost|budget|revenue|grant|(?:a|per) (?:month|year)", re.I)
ID_WORD = re.compile(r"\b(?:section|bill|act|code|number|no\.|pages?|resolution|study|isp|finding|item|votes?"
                     r"|hb|sb|title|chapter|rule|amendment|district|room|line)\b", re.I)
THOUSANDS_PAT = r"\d \d{3}"


def thousands_spaces(s: str) -> list[int]:
    """Offsets of the spaces in s that split one number's thousands group."""
    out = []
    for m in THOUSANDS.finditer(s):
        # An id word right before ("Bill 10 001") always wins; a little further
        # back ("page 337 is the summary 28 000") it only blocks a non-000 group.
        if ID_WORD.search(s[max(0, m.start() - 12):m.start()]):
            continue
        money = MONEY.search(s[max(0, m.start() - 60):m.start()] + " " + s[m.end():m.end() + 30])
        if m.group(2).endswith(" 000") or (money and not ID_WORD.search(s[max(0, m.start() - 30):m.start()])):
            out += [i for i in range(m.start(2), m.end()) if s[i] == " "]
    return out


def comma_text(s: str, cuts: list[int]) -> str:
    for i in sorted(cuts, reverse=True):
        s = s[:i] + "," + s[i + 1:]
    return s


def comma_words(words: list[dict], text_: str, cuts: list[int]) -> list[dict] | None:
    """Merge the word after each cut into the word before it, or None when the
    words do not line up with the text exactly."""
    if " ".join(str(w.get("text") or "") for w in words) != text_:
        return None
    starts, n = [], 0
    for w in words:
        starts.append(n)
        n += len(str(w.get("text") or "")) + 1
    at = {n - 1 for n in starts[1:]}
    if not set(cuts) <= at:
        return None
    out: list[dict] = []
    for w, st in zip(words, starts, strict=True):
        if out and st - 1 in cuts:
            prev = out[-1]
            confs = [c for c in (prev.get("confidence"), w.get("confidence")) if c is not None]
            out[-1] = {**prev, "text": f"{prev['text']},{w['text']}", "end_ms": w.get("end_ms", prev.get("end_ms")),
                       "confidence": min(confs) if confs else None}
        else:
            out.append(w)
    return out


def plan_thousands(seg: dict) -> tuple[str, dict | None]:
    old = seg["text"] or ""
    found = len(THOUSANDS.findall(old))
    cuts = thousands_spaces(old)
    if not cuts:
        # A 4+ digit first group ("Senate Bill 2020 643") never matches THOUSANDS.
        return ("left_ambiguous" if found else "left_not_a_group" if re.search(THOUSANDS_PAT, old) else "clean"), None
    if seg.get("text_corrections"):
        return "skip_text_corrections", None
    new = comma_text(old, cuts)
    words = seg.get("words")
    new_words = None
    if words:
        new_words = comma_words(words, old, cuts)
        if new_words is None or " ".join(w["text"] for w in new_words) != new:
            return "skip_words_differ", None
    return "repair", {"table": "transcript_segments", "id": seg["id"], "hearing_id": str(seg["hearing_id"]),
                      "idx": seg["idx"], "old_text": old, "new_text": new,
                      "old_words": words, "new_words": new_words,
                      "left_in_segment": found - len(cuts)}


def join_text(s: str, split: re.Pattern = SPLIT) -> str:
    return split.sub("", s)


def _joins(prev: str, cur: str, split: re.Pattern) -> bool:
    return bool(split.search(f"{prev[-1:]} {cur[:2]}")) if prev and cur else False


def join_words(words: list[dict], split: re.Pattern = SPLIT) -> list[dict]:
    """Merge a stored word into the one before it where join_text drops the space."""
    out: list[dict] = []
    for w in words:
        if out and _joins(str(out[-1].get("text") or ""), str(w.get("text") or ""), split):
            prev = out[-1]
            confs = [c for c in (prev.get("confidence"), w.get("confidence")) if c is not None]
            out[-1] = {**prev, "text": f"{prev['text']}{w['text']}", "end_ms": w.get("end_ms", prev.get("end_ms")),
                       "confidence": min(confs) if confs else None}
        else:
            out.append(w)
    return out


def _flat(s: str) -> str:
    return " ".join(s.split())


def plan_segment(seg: dict, split: re.Pattern = SPLIT) -> tuple[str, dict | None]:
    """(outcome, change) for one stored segment row."""
    old = seg["text"] or ""
    new = join_text(old, split)
    if new == old:
        return "clean", None
    if seg.get("text_corrections"):
        return "skip_text_corrections", None
    words = seg.get("words")
    new_words = None
    if words:
        if _flat(" ".join(str(w.get("text") or "") for w in words)) != _flat(old):
            return "skip_words_differ", None
        new_words = join_words(words, split)
        if _flat(" ".join(w["text"] for w in new_words)) != _flat(new):
            return "skip_words_differ", None
    return "repair", {"table": "transcript_segments", "id": seg["id"], "hearing_id": str(seg["hearing_id"]),
                      "idx": seg["idx"], "old_text": old, "new_text": new,
                      "old_words": words, "new_words": new_words}


SEGMENTS_SQL = text("""
SELECT s.id, s.hearing_id, s.idx, s.text, s.words, s.text_corrections, h.title, h.date
FROM transcript_segments s JOIN hearings h ON h.id = s.hearing_id
WHERE h.post_processing_flags->'transcription'->>'provider' = 'local'
  AND s.text ~ :pat
ORDER BY h.date, s.hearing_id, s.idx
""")
ALL_SEGMENTS_SQL = text("""
SELECT s.id, s.hearing_id, s.idx, s.text, s.words, s.text_corrections, h.title, h.date
FROM transcript_segments s JOIN hearings h ON h.id = s.hearing_id
WHERE s.text ~ :pat
ORDER BY h.date, s.hearing_id, s.idx
""")
ALL_TURNS_SQL = text("""
SELECT t.id, t.hearing_id, t.seg_start_idx, t.seg_end_idx, t.text FROM transcript_turns t WHERE t.text ~ :pat
""")
ALL_MOMENTS_SQL = text("""
SELECT m.id, m.hearing_id, m.seg_start_idx, m.seg_end_idx, m.quote FROM hearing_moments m WHERE m.quote ~ :pat
""")
TURNS_SQL = text("""
SELECT t.id, t.hearing_id, t.seg_start_idx, t.seg_end_idx, t.text FROM transcript_turns t JOIN hearings h ON h.id = t.hearing_id
WHERE h.post_processing_flags->'transcription'->>'provider' = 'local' AND t.text ~ :pat
""")
MOMENTS_SQL = text("""
SELECT m.id, m.hearing_id, NULL AS seg_start_idx, NULL AS seg_end_idx, m.quote FROM hearing_moments m JOIN hearings h ON h.id = m.hearing_id
WHERE h.post_processing_flags->'transcription'->>'provider' = 'local' AND m.quote ~ :pat
""")
EMBEDDED_SQL = text("SELECT count(*) FROM segment_embeddings WHERE hearing_id = :h AND segment_idx = ANY(:idx)")


async def build_thousands_plan(db) -> tuple[list[dict], Counter, Counter]:
    """Segments by thousands_spaces; turns and moment quotes take the same
    "551 000" -> "551,000" swaps from the repaired segments they hold."""
    segs = [dict(r._mapping) for r in (await db.execute(ALL_SEGMENTS_SQL, {"pat": THOUSANDS_PAT}))]
    changes, outcomes, by_hearing = [], Counter(), Counter()
    swaps: dict[str, dict[int, list[tuple[str, str]]]] = {}
    for seg in segs:
        outcome, change = plan_thousands(seg)
        outcomes[outcome] += 1
        if change:
            outcomes["left_ambiguous_in_repaired_segment"] += change.pop("left_in_segment")
            changes.append(change)
            by_hearing[(change["hearing_id"], f"{seg['date']} {seg['title']}")] += 1
            cuts = set(thousands_spaces(change["old_text"]))
            pairs = [(m.group(0), m.group(0).replace(" ", ",")) for m in THOUSANDS.finditer(change["old_text"])
                     if m.start(2) in cuts]
            swaps.setdefault(change["hearing_id"], {})[seg["idx"]] = pairs
    for table, sql, col in (("transcript_turns", ALL_TURNS_SQL, "text"), ("hearing_moments", ALL_MOMENTS_SQL, "quote")):
        for r in (await db.execute(sql, {"pat": THOUSANDS_PAT})):
            m = r._mapping
            held = swaps.get(str(m["hearing_id"]), {})
            pairs = [p for i, ps in held.items()
                     if m["seg_start_idx"] is not None and m["seg_start_idx"] <= i <= m["seg_end_idx"] for p in ps]
            new = m[col]
            for a, b in pairs:
                new = new.replace(a, b, 1)
            if new == m[col]:
                outcomes[f"{table}_left"] += 1
                continue
            changes.append({"table": table, "id": m["id"], "hearing_id": str(m["hearing_id"]),
                            "old_text": m[col], "new_text": new})
            outcomes[f"{table}_repair"] += 1
    return changes, outcomes, by_hearing


async def build_plan(db, kind: str = "numbers") -> tuple[list[dict], Counter, Counter]:
    if kind == "thousands":
        return await build_thousands_plan(db)
    split, pat = KINDS[kind]
    segs = [dict(r._mapping) for r in (await db.execute(SEGMENTS_SQL, {"pat": pat}))]
    changes, outcomes, by_hearing = [], Counter(), Counter()
    titles, kept = {}, {}
    for seg in segs:
        outcome, change = plan_segment(seg, split)
        outcomes[outcome] += 1
        if outcome.startswith("skip"):
            kept.setdefault(str(seg["hearing_id"]), []).append(seg["idx"])
        if change:
            changes.append(change)
            titles[change["hearing_id"]] = f"{seg['date']} {seg['title']}"
            by_hearing[(change["hearing_id"], titles[change["hearing_id"]])] += 1
    # Turns and moment quotes are derived from these segments: repair them only
    # in hearings whose segments are repaired, with the same whitespace join, and
    # leave a turn alone when it holds a segment that was skipped.
    repaired = {c["hearing_id"] for c in changes}
    for table, sql, col in (("transcript_turns", TURNS_SQL, "text"), ("hearing_moments", MOMENTS_SQL, "quote")):
        for r in (await db.execute(sql, {"pat": pat})):
            m = r._mapping
            if str(m["hearing_id"]) not in repaired:
                outcomes[f"{table}_skip_hearing_not_repaired"] += 1
                continue
            if m["seg_start_idx"] is not None and any(
                    m["seg_start_idx"] <= i <= m["seg_end_idx"] for i in kept.get(str(m["hearing_id"]), [])):
                outcomes[f"{table}_skip_holds_skipped_segment"] += 1
                continue
            changes.append({"table": table, "id": m["id"], "hearing_id": str(m["hearing_id"]),
                            "old_text": m[col], "new_text": join_text(m[col], split)})
            outcomes[f"{table}_repair"] += 1
    return changes, outcomes, by_hearing


async def embedded_count(db, changes: list[dict]) -> int:
    by_h: dict[str, list[int]] = {}
    for c in changes:
        if c["table"] == "transcript_segments":
            by_h.setdefault(c["hearing_id"], []).append(c["idx"])
    n = 0
    for h, idx in by_h.items():
        n += (await db.execute(EMBEDDED_SQL, {"h": h, "idx": idx})).scalar_one()
    return n


_COL = {"transcript_segments": "text", "transcript_turns": "text", "hearing_moments": "quote"}


async def apply(db, changes: list[dict]) -> Counter:
    done = Counter()
    for c in changes:
        col = _COL[c["table"]]
        params = {"id": c["id"], "old": c["old_text"], "new": c["new_text"]}
        if c["table"] == "transcript_segments" and c["new_words"] is not None:
            sql = ("UPDATE transcript_segments SET text = :new, words = CAST(:words AS jsonb) "
                   "WHERE id = :id AND text = :old AND text_corrections IS NULL")
            params["words"] = json.dumps(c["new_words"])
        else:
            sql = f"UPDATE {c['table']} SET {col} = :new WHERE id = :id AND {col} = :old"
            if c["table"] == "transcript_segments":
                sql += " AND text_corrections IS NULL"
        res = await db.execute(text(sql), params)
        done[(c["table"], "updated" if res.rowcount == 1 else "changed_since_plan")] += 1
    return done


async def undo(db, changes: list[dict]) -> Counter:
    done = Counter()
    for c in changes:
        col = _COL[c["table"]]
        params = {"id": c["id"], "old": c["old_text"], "new": c["new_text"]}
        if c["table"] == "transcript_segments" and c.get("new_words") is not None:
            sql = "UPDATE transcript_segments SET text = :old, words = CAST(:words AS jsonb) WHERE id = :id AND text = :new"
            params["words"] = json.dumps(c["old_words"])
        else:
            sql = f"UPDATE {c['table']} SET {col} = :old WHERE id = :id AND {col} = :new"
        res = await db.execute(text(sql), params)
        done[(c["table"], "restored" if res.rowcount == 1 else "changed_since_repair")] += 1
    return done


def _sample(changes: list[dict], n: int, split: re.Pattern = SPLIT) -> list[dict]:
    segs = [c for c in changes if c["table"] == "transcript_segments"]
    step = max(1, len(segs) // n) if segs else 1
    out = []
    for c in segs[::step][:n]:
        m = split.search(c["old_text"])
        a, b = max(0, m.start() - 40), m.end() + 30
        after = c["new_text"][a:b] if split is THOUSANDS else join_text(c["old_text"][a:b], split)
        out.append({"hearing": c["hearing_id"][:8], "idx": c["idx"], "before": c["old_text"][a:b], "after": after})
    return out


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the repair (default: dry run)")
    ap.add_argument("--log", default="split_numbers_undo.jsonl", help="undo log written before --apply")
    ap.add_argument("--undo", metavar="LOG", help="put back the old values recorded in LOG")
    ap.add_argument("--kind", choices=sorted([*KINDS, "thousands"]), default="numbers", help="which split to join")
    ap.add_argument("--sample", type=int, default=20)
    a = ap.parse_args()
    if a.undo:
        changes = [json.loads(line) for line in Path(a.undo).read_text().splitlines() if line.strip()]
        async with session_scope() as db:
            print(json.dumps({f"{t}:{k}": v for (t, k), v in (await undo(db, changes)).items()}))
        return
    async with session_scope() as db:
        split = THOUSANDS if a.kind == "thousands" else KINDS[a.kind][0]
        changes, outcomes, by_hearing = await build_plan(db, a.kind)
        segs = [c for c in changes if c["table"] == "transcript_segments"]
        report = {
            "outcomes": dict(outcomes),
            "segments_to_repair": len(segs),
            "joins": sum(len(thousands_spaces(c["old_text"])) if a.kind == "thousands" else len(split.findall(c["old_text"]))
                         for c in segs),
            "hearings": len(by_hearing),
            "embedded_segments_to_reembed": await embedded_count(db, changes),
            "by_hearing": [{"hearing": h, "title": t, "segments": n} for (h, t), n in by_hearing.most_common()],
            "sample": _sample(changes, a.sample, split),
        }
        print(json.dumps(report, indent=1, default=str))
        if not a.apply:
            return
        Path(a.log).write_text("".join(json.dumps(c, default=str) + "\n" for c in changes))
        log.info("undo log: %s (%d rows)", a.log, len(changes))
        print(json.dumps({f"{t}:{k}": v for (t, k), v in (await apply(db, changes)).items()}))


if __name__ == "__main__":
    asyncio.run(_main())
