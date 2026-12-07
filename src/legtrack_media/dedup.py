"""Conservative duplicate-recording detector (PURE — no DB, no network).

Some recorded hearings contain the SAME proceeding twice (a doubled recording),
which inflates quote counts, search hits and chapter lists and lets a
``[timestamp]`` citation point into the duplicate half (a Trust-P0 pollution).

This module DETECTS and FLAGS doubling; it never deletes. The flag is advisory —
some "doubles" may be REAL two-chamber sessions (a Senate committee then a House
committee hearing the same agenda + witnesses back-to-back), so the calibrated
posture per ``2026-06-05-dup-recording-sweep-results.md`` is detect-and-flag,
keep the better pass, confirm before trimming.

Method (ported + calibrated from ``/tmp/dup-sweep2.mjs``): a DIRECTIONAL 5-gram
word-shingle overlap — *what fraction of the transcript's second half replays its
first half?* Robust to the fact that the duplicate is a RE-transcription (fuzzy,
not byte-identical). Calibrated against two known cases:

  - SLIQ 31418 → 0.92 (doubled ✓)
  - SLIQ 31424 → 0.33 (clean ✓ — formulaic county-audit repetition, NOT a double)

Flag threshold ``>= 0.45``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Default flag threshold — calibrated: 31418=0.92 doubled, 31424=0.33 clean.
FLAG_THRESHOLD = 0.45
# 5-gram word shingles: specific enough that boilerplate rarely matches.
SHINGLE_K = 5
# Below this segment count the half-vs-half comparison is too noisy to trust.
MIN_SEGMENTS = 20

_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class DedupResult:
    """Outcome of the conservative doubling check for one transcript.

    - ``score``: fraction (0..1) of the 2nd-half 5-grams that replay the 1st half.
    - ``flagged``: ``score >= threshold`` AND enough segments to judge.
    - ``segment_count`` / ``half_index``: the split point (first 2nd-half segment).
    - ``duplicated_span_ms``: approximate ``(start_ms, end_ms)`` of the replayed
      tail (the 2nd half) when flagged, else None — the SPAN to mark for
      downstream consumers, NEVER a delete instruction.
    """

    score: float
    flagged: bool
    segment_count: int
    half_index: int
    threshold: float = FLAG_THRESHOLD
    duplicated_span_ms: tuple[int, int] | None = None
    # The de-duplicated content boundary (ms): end of the FIRST copy = start of the
    # dead-air gap before the replay. The clean content is [0, content_boundary_ms);
    # downstream trims chapters + clamps the player to it. None when not flagged.
    content_boundary_ms: int | None = None
    reasons: list[str] = field(default_factory=list)


def _norm(text: str | None) -> str:
    s = (text or "").lower()
    s = _NON_ALNUM_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _tokens(segments: list[dict]) -> list[str]:
    """Normalize + join segment texts, then split into words length > 2."""
    joined = " ".join(_norm(seg.get("text")) for seg in segments)
    return [w for w in joined.split(" ") if len(w) > 2]


def _shingles(tokens: list[str], k: int) -> set[str]:
    out: set[str] = set()
    for i in range(0, len(tokens) - k + 1):
        out.add(" ".join(tokens[i : i + k]))
    return out


def _seg_ms(seg: dict, key: str) -> int | None:
    v = seg.get(key)
    if isinstance(v, bool):  # guard: bools are ints in Python
        return None
    if isinstance(v, (int, float)):
        return int(v)
    return None


# A real recess/dead-air gap between the two copies is at least this long (ms).
_MIN_GAP_MS = 120_000
# Replay-offset detection: a duplicated line must be this distinctive…
_OFFSET_MIN_WORDS = 10
# …its copies at least this far apart (formulaic lines repeat locally)…
_OFFSET_MIN_MS = 10 * 60_000
# …offsets cluster within this tolerance (re-transcription timing jitter)…
_OFFSET_TOLERANCE_MS = 90_000
# …and a cluster needs this many independent lines to count as a replay.
_OFFSET_MIN_SUPPORT = 3


def _replay_offset_ms(segments: list[dict]) -> int | None:
    """Smallest sustained copy-to-copy time offset, i.e. where the FIRST replay
    starts. Handles recordings with MORE than two copies (a tripled recording's
    half-vs-half comparison puts the midpoint inside copy 2, so gap/midpoint
    boundaries land one copy too late — bit us on Joint Auditing 2026-06-05).

    Distinctive lines (>= 10 words) that recur are paired consecutive-occurrence
    by consecutive-occurrence; their offsets are clustered (90s tolerance) and
    the SMALLEST cluster with >= 3 independent supporting lines wins (median).
    Returns None when there is no sustained replay offset (e.g. genuinely
    formulaic proceedings) — callers fall back to the gap heuristic.
    """
    offsets: list[int] = []
    last_seen: dict[str, int] = {}
    for seg in segments:
        text = _norm(seg.get("text"))
        if len(text.split(" ")) < _OFFSET_MIN_WORDS:
            continue
        start = _seg_ms(seg, "start_ms")
        if start is None:
            continue
        prev = last_seen.get(text)
        if prev is not None and start - prev >= _OFFSET_MIN_MS:
            offsets.append(start - prev)
        last_seen[text] = start

    if len(offsets) < _OFFSET_MIN_SUPPORT:
        return None

    # Cluster the sorted offsets, then take the smallest well-supported one.
    offsets.sort()
    clusters: list[list[int]] = [[offsets[0]]]
    for off in offsets[1:]:
        if off - clusters[-1][-1] <= _OFFSET_TOLERANCE_MS:
            clusters[-1].append(off)
        else:
            clusters.append([off])
    for cluster in clusters:  # sorted ascending → first hit is the smallest
        if len(cluster) >= _OFFSET_MIN_SUPPORT:
            return cluster[len(cluster) // 2]
    return None


def _content_boundary_ms(segments: list[dict], half: int) -> int | None:
    """Start of the first replay = end of the clean content [0, boundary).

    Preferred: the sustained replay offset (where copy 2 begins) — correct even
    when the recording holds three or more copies. Fallbacks: the largest
    dead-air gap (>= 2 min) in the first ~60%, then the half-point start when
    the copies abut with no offset signal. Used to trim chapters + transcript
    reads and clamp the player to one copy.
    """
    offset = _replay_offset_ms(segments)
    if offset is not None:
        return offset

    limit = min(max(half, int(len(segments) * 0.6)), len(segments) - 1)
    best_gap = 0
    boundary: int | None = None
    for i in range(limit):
        cur_end = _seg_ms(segments[i], "end_ms")
        nxt_start = _seg_ms(segments[i + 1], "start_ms")
        if cur_end is None or nxt_start is None:
            continue
        gap = nxt_start - cur_end
        if gap > best_gap:
            best_gap, boundary = gap, cur_end
    if boundary is not None and best_gap >= _MIN_GAP_MS:
        return boundary
    return _seg_ms(segments[half], "start_ms")  # copies abut → fall back to midpoint


def detect_doubling(
    segments: list[dict],
    *,
    threshold: float = FLAG_THRESHOLD,
    k: int = SHINGLE_K,
) -> DedupResult:
    """Score how much of a transcript's 2nd half replays its 1st half, and FLAG.

    ``segments`` is an ordered list of dicts with at least a ``text`` field, and
    ideally ``start_ms`` / ``end_ms`` (used only to report the duplicated span;
    their absence doesn't change the score). Pure: no DB, no network, no mutation.

    Conservative by construction — it only ever returns a score + a boolean + an
    advisory span. It NEVER decides to delete anything; that's a human/operator
    call per the sweep-results caveat (some doubles are real two-chamber sessions).
    """
    n = len(segments)
    if n < MIN_SEGMENTS:
        return DedupResult(
            score=0.0,
            flagged=False,
            segment_count=n,
            half_index=n,
            threshold=threshold,
            reasons=[f"too_few_segments(<{MIN_SEGMENTS})"],
        )

    half = n // 2
    first = _shingles(_tokens(segments[:half]), k)
    second = _shingles(_tokens(segments[half:]), k)
    if not second:
        return DedupResult(
            score=0.0,
            flagged=False,
            segment_count=n,
            half_index=half,
            threshold=threshold,
            reasons=["empty_second_half_shingles"],
        )

    hit = sum(1 for sh in second if sh in first)
    score = round(hit / len(second), 4)
    flagged = score >= threshold

    span: tuple[int, int] | None = None
    content_boundary: int | None = None
    if flagged:
        # The replayed tail = the 2nd half [half : n). Report its time span when we
        # have timestamps; this is the region a downstream consumer would collapse
        # to one copy — advisory only, never a delete.
        start = _seg_ms(segments[half], "start_ms")
        end = _seg_ms(segments[-1], "end_ms")
        if start is not None and end is not None and end >= start:
            span = (start, end)
        content_boundary = _content_boundary_ms(segments, half)

    reasons = [f"second_half_replay={score:.2f}"]
    if flagged:
        reasons.append(f">=threshold({threshold})_FLAG_ONLY_never_delete")

    return DedupResult(
        score=score,
        flagged=flagged,
        segment_count=n,
        half_index=half,
        threshold=threshold,
        duplicated_span_ms=span,
        content_boundary_ms=content_boundary,
        reasons=reasons,
    )


def stored_dedup(post_processing_flags: dict | None) -> dict:
    """The persisted ``dedup_result`` mapping from ``hearings.post_processing_flags``
    (written by the worker / ``backfill_dedup``), or ``{}`` when absent."""
    return (post_processing_flags or {}).get("dedup_result") or {}


def content_duration_ms_for(
    duration_ms: int | None, post_processing_flags: dict | None
) -> int | None:
    """De-duplicated content length for player clamps.

    When the dedup flagger marked the recording as doubled, this is the loop
    point (where the replay begins) so consumers can hide the repeat. Prefers
    the precise ``content_boundary_ms`` (end of the first copy); falls back to
    the replayed-span start when an older flag lacks it. Equals ``duration_ms``
    when not flagged (or when the flag carries no usable boundary).
    """
    dedup = stored_dedup(post_processing_flags)
    if dedup.get("flagged"):
        boundary = dedup.get("content_boundary_ms")
        if isinstance(boundary, int) and boundary > 0:
            return boundary
        span = dedup.get("duplicated_span_ms") or []
        if len(span) == 2 and isinstance(span[0], int) and span[0] > 0:
            return span[0]
    return duration_ms


def replay_start_ms(
    duration_ms: int | None, post_processing_flags: dict | None
) -> int | None:
    """Loop point of a flagged doubled recording, or None when there is
    nothing to hide (not flagged, no usable boundary, or the boundary doesn't
    actually fall inside the recording)."""
    cap = content_duration_ms_for(duration_ms, post_processing_flags)
    if cap is not None and duration_ms is not None and cap < duration_ms:
        return cap
    return None


def trim_to_content(
    segments: list, duration_ms: int | None, post_processing_flags: dict | None
) -> list:
    """Drop the replayed half of a doubled recording from a segment list.

    The dedup flagger never deletes rows (flag-never-delete); public READS call
    this so transcripts don't show the repeated half and clicking a line can't
    seek past the real end of the content. Keeps every segment that STARTS
    before the loop point (a segment straddling the boundary is real content).
    No-op when the recording isn't flagged. Accepts anything with a
    ``start_ms`` attribute (ORM rows, schema objects).
    """
    cap = replay_start_ms(duration_ms, post_processing_flags)
    if cap is None:
        return segments
    return [s for s in segments if s.start_ms < cap]
