"""Build a hearing's record transcript from its live capture.

The live service (modules/live) transcribes a hearing while it airs, on its own clock: each
connection to the stream starts where the last one stopped, plus the wall time in between,
so its times are not seek offsets into the archived video. This module puts the live words on
the archive recording's clock and finds the stretches live never heard: before capture started,
reconnect drops, connections it could not place. Only those get local ASR, so a hearing is
paid for once, by the live stream.

Placing works from short ASR probes of the archive audio. A run of ANCHOR_N words that occurs
once in a probe and once in the live words pins one offset; each live connection takes the
median of its anchors. On the 2026-11-16 House Early Childhood Subcommittee (2.7 h, four
connections) the per-connection offsets differed by up to 12 s, and anchors within one
connection sat within 3.6 to 5.4 s of each other (p10 to p90) with live word times guessed by
even spread; real word times do better.

The probes inside live coverage double as the quality gate: their words are compared with the
live words over the same stretch. Whisper against AssemblyAI text runs about 95% agreement on
committee audio (scripts/local_asr/README.md), so a low score means the live text is wrong for
this recording (a wrong stream, a dead feed), and the hearing goes back to batch.

Pure Python with no package imports, so transcribe_turns.py can carry it to the ASR box next to
word_speakers.py. Words are (start_s, end_s, text, confidence) with a leading space on text,
the shape transcribe_turns.py uses for whisper words.
"""
from __future__ import annotations

import difflib
import re
import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Callable

ANCHOR_N = 4           # words in a run that pins an offset
PROBE_S = 60.0         # length of an ASR probe of the archive audio
PROBE_EVERY_S = 600.0  # one probe this often across the recording
SEEK_S = 45.0          # half-width of the extra probe for a connection the regular probes missed
MIN_ANCHORS = 5        # fewer and a connection is not placed; its stretch gets ASR instead
MAX_SPREAD_S = 8.0     # p10 to p90 of a connection's anchors; wider means its clock drifted
MIN_GAP_S = 2.0        # shorter holes in live coverage are pauses, not missed speech
EDGE_S = 3.0           # ASR runs this far past each side of a gap; words keep to the gap itself
GATE_AGREEMENT = 0.80  # median probe agreement live text must reach to stand as the record

Word = tuple[float, float, str, float | None]
Row = dict  # {"start", "end", "text", "words": [Word], "source": "live" | "asr"}
Hear = Callable[[float, float], list[Row]]


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _turn_words(turn: dict) -> list[Word]:
    """The turn's formatted text as words, timed from the provider's word times where they match.

    The formatted text is what the record shows ("$1.5 million", "H.B. 1001"); provider words can
    be spelled differently, so they are matched by normalized form and the rest are placed
    evenly between their timed neighbours (or across the turn when no word times were kept).
    """
    shown = turn["text"].split()
    if not shown:
        return []
    start, end = turn["start_ms"] / 1000, turn["end_ms"] / 1000
    times: list[tuple[float, float, float | None] | None] = [None] * len(shown)
    timed = turn.get("words") or []
    if timed:
        matcher = difflib.SequenceMatcher(None, [" ".join(tokens(w)) for w in shown],
                                          [" ".join(tokens(w["text"])) for w in timed], autojunk=False)
        for block in matcher.get_matching_blocks():
            for k in range(block.size):
                w = timed[block.b + k]
                times[block.a + k] = (w["start_ms"] / 1000, w["end_ms"] / 1000, w.get("confidence"))
    known = [i for i, t in enumerate(times) if t is not None]
    out: list[Word] = []
    for i, text in enumerate(shown):
        if times[i] is not None:
            a, b, conf = times[i]
        else:
            lo = max((k for k in known if k < i), default=None)
            hi = min((k for k in known if k > i), default=None)
            left = times[lo][1] if lo is not None else start
            right = times[hi][0] if hi is not None else end
            first = lo + 1 if lo is not None else 0
            count = (hi if hi is not None else len(shown)) - first
            step = max(right - left, 0) / max(count, 1)
            a, b, conf = left + (i - first) * step, left + (i - first + 1) * step, None
        out.append((round(a, 3), round(max(a, b), 3), " " + text, conf))
    return out


def _runs(words: list[tuple[float, str]]) -> dict[tuple[str, ...], float]:
    """Each word run that occurs exactly once, with the time of its first word."""
    seen: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for i in range(len(words) - ANCHOR_N + 1):
        seen[tuple(w for _, w in words[i:i + ANCHOR_N])].append(words[i][0])
    return {k: v[0] for k, v in seen.items() if len(v) == 1}


def _flat(words: list[Word]) -> list[tuple[float, str]]:
    return [(w[0], t) for w in words for t in tokens(w[2])]


def _spread(values: list[float]) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(0.9 * len(values)))] - values[int(0.1 * len(values))]


def _agreement(heard: list[str], live: list[str]) -> float | None:
    if len(heard) < 20:
        return None
    blocks = difflib.SequenceMatcher(None, heard, live, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(heard)


def place(turns: list[dict], hear: Hear, duration_s: float) -> tuple[list[Row], dict]:
    """Live words on the archive clock plus ASR rows for every stretch live missed, and a report.

    `turns` are the live service's final turns (/api/transcript segments). `hear(a, b)` runs
    ASR on archive seconds [a, b) and returns rows on the archive clock. When the gate fails the
    gaps are left unheard, since the hearing goes to batch anyway.
    """
    by_connection: dict[str, list[tuple[dict, list[Word]]]] = defaultdict(list)
    for turn in sorted(turns, key=lambda t: t["start_ms"]):
        words = _turn_words(turn)
        if words:
            by_connection[turn["connection_id"]].append((turn, words))
    live_flat = {cid: _flat([w for _, ws in items for w in ws]) for cid, items in by_connection.items()}
    every_live = [(t, w, cid) for cid, flat in live_flat.items() for t, w in flat]
    every_live.sort()
    live_runs = _runs([(t, w) for t, w, _ in every_live])
    run_owner = {}
    for i in range(len(every_live) - ANCHOR_N + 1):
        key = tuple(w for _, w, _ in every_live[i:i + ANCHOR_N])
        if key in live_runs and key not in run_owner:
            run_owner[key] = every_live[i][2]

    probes: dict[tuple[float, float], list[Row]] = {}

    def probe(a: float, b: float) -> None:
        a, b = max(0.0, a), min(duration_s, b)
        if b - a >= 10 and (a, b) not in probes:
            probes[(a, b)] = hear(a, b)

    def anchors() -> dict[str, list[float]]:
        # A seek probe can overlap a regular one; words heard twice would make every run there
        # look repeated, so each stretch of audio counts once.
        heard, spans = [], []
        for (a, b), probe_rows in sorted(probes.items()):
            heard += [x for r in probe_rows for x in _flat(r["words"])
                      if not any(sa <= x[0] < sb for sa, sb in spans)]
            spans.append((a, b))
        found: dict[str, list[float]] = defaultdict(list)
        for key, at in _runs(sorted(heard)).items():
            if key in live_runs:
                found[run_owner[key]].append(at - live_runs[key])
        return found

    t = 0.0
    while t < duration_s:
        probe(t, t + PROBE_S)
        t += PROBE_EVERY_S
    found = anchors()
    every = [o for v in found.values() for o in v]
    if every:
        overall = statistics.median(every)
        for cid, flat in live_flat.items():
            if len(found.get(cid, [])) < MIN_ANCHORS and flat:
                middle = (flat[0][0] + flat[-1][0]) / 2 + overall
                probe(middle - SEEK_S, middle + SEEK_S)
        found = anchors()

    connections, shift = {}, {}
    for cid in by_connection:
        values = found.get(cid, [])
        info = {"anchors": len(values), "turns": len(by_connection[cid])}
        if len(values) >= MIN_ANCHORS:
            info["offset_s"] = round(statistics.median(values), 3)
            info["spread_s"] = round(_spread(values), 3)
            if info["spread_s"] <= MAX_SPREAD_S:
                shift[cid] = statistics.median(values)
        info["placed"] = cid in shift
        connections[cid] = info

    # Live rows on the archive clock. A reconnect can replay audio the last connection already
    # heard, so a later connection only keeps words after the coverage before it.
    rows: list[Row] = []
    covered: list[list[float]] = []
    for cid in sorted(shift, key=lambda c: by_connection[c][0][1][0][0] + shift[c]):
        done = covered[-1][1] if covered else -1.0
        span = None
        for _turn, words in by_connection[cid]:
            moved = [(round(a + shift[cid], 3), round(b + shift[cid], 3), text, conf) for a, b, text, conf in words]
            moved = [w for w in moved if w[0] >= max(done, 0) and w[1] <= duration_s]
            if not moved:
                continue
            rows.append({"start": moved[0][0], "end": moved[-1][1], "words": moved, "source": "live",
                         "text": "".join(w[2] for w in moved).strip()})
            span = [span[0] if span else moved[0][0], moved[-1][1]]
        if span:
            covered.append(span)
    merged: list[list[float]] = []
    for a, b in sorted(covered):
        if merged and a - merged[-1][1] < MIN_GAP_S:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    gaps, edge = [], 0.0
    for a, b in merged:
        if a - edge >= MIN_GAP_S:
            gaps.append([round(edge, 3), round(a, 3)])
        edge = max(edge, b)
    if duration_s - edge >= MIN_GAP_S:
        gaps.append([round(edge, 3), round(duration_s, 3)])

    live_words = sorted((w for r in rows for w in r["words"]), key=lambda w: w[0])
    scores = []
    for (a, b), probe_rows in sorted(probes.items()):
        if not any(ca <= a and b <= cb for ca, cb in merged):
            continue
        heard = [t for w in (w for r in probe_rows for w in r["words"]) if a + EDGE_S <= w[0] < b - EDGE_S
                 for t in tokens(w[2])]
        live = [t for w in live_words if a + EDGE_S <= w[0] < b - EDGE_S for t in tokens(w[2])]
        score = _agreement(heard, live)
        if score is not None:
            scores.append(round(score, 3))
    agreement = statistics.median(scores) if scores else None
    if not shift:
        gate = {"passed": False, "reason": "No live connection could be placed on the recording."}
    elif agreement is None:
        gate = {"passed": False, "reason": "No probe fell inside live coverage to check the live text."}
    elif agreement < GATE_AGREEMENT:
        gate = {"passed": False, "reason": f"Live text agreed with the recording on {agreement:.0%} of probe words."}
    else:
        gate = {"passed": True, "reason": None}
    for a, b in (gaps if gate["passed"] else []):
        lo, hi = max(0.0, a - EDGE_S), min(duration_s, b + EDGE_S)
        source = next((rs for (pa, pb), rs in probes.items() if pa <= lo and hi <= pb), None)
        for r in source if source is not None else hear(lo, hi):
            kept = [w for w in r["words"] if a <= (w[0] + w[1]) / 2 < b]
            if kept:
                rows.append({"start": kept[0][0], "end": kept[-1][1], "words": kept, "source": "asr",
                             "text": "".join(w[2] for w in kept).strip()})

    report = {
        "connections": connections,
        "live_s": round(sum(b - a for a, b in merged), 1),
        "duration_s": round(duration_s, 1),
        "gaps": gaps,
        "gap_s": round(sum(b - a for a, b in gaps), 1),
        "probes": len(probes),
        "probe_agreement": agreement,
        "probe_scores": scores,
        "gate": gate,
    }
    rows.sort(key=lambda r: r["start"])
    return rows, report
