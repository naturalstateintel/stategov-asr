"""LLM topic-segmentation (W4) — hearing chapters via OpenRouter.

Builds a topic-boundary prompt over a hearing's transcript segments, calls an LLM
(default **Sonnet 4.6**, escalating to **Opus 4.8** for long / low-confidence
transcripts — never Haiku), then parses + validates the JSON chapter list.

Trust posture (per the chaptering decision doc):
  - Inherently cited — every chapter is a transcript timestamp (jump-to-source).
  - Neutral titles — descriptive, never characterized ("Review of CACD report",
    not "contentious grilling"). Enforced by the prompt's neutrality clause.
  - Entity-corrected names — runs AFTER the entity pass so titles use fixed names.
  - Hide-not-fake — any parse/transport failure returns ``[]`` so the caller falls
    back to the SLIQ agenda, then to nothing. Never invents chapters.

The network call is injectable (``complete=``) so the parser/router unit-test
against a captured response with no OpenRouter dependency.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .config import get_settings
from .dedup import detect_doubling

log = logging.getLogger("media.chaptering")

# A measure number leading a title ("HB1050 …") — reuse the live-side shape.
_BILL_RE = re.compile(r"\b([A-Z]{1,4}\d{1,5})\b")

CompleteFn = Callable[[str, list[dict]], Awaitable[str]]

SYSTEM_PROMPT = (
    "You segment an Arkansas legislative committee hearing transcript into a small "
    "set of topic chapters for a video timeline. Return ONLY JSON.\n\n"
    "Rules:\n"
    "- Mark a NEW chapter at a real topic boundary: a new agenda item, a new "
    "bill/measure, a new witness or panel, a vote, or a clear procedural "
    "transition (call to order, recess, adjournment).\n"
    "- Scale the number of chapters to the LENGTH of the hearing: roughly one "
    "chapter every 8–12 minutes (so ~4–12 for a 1–2h hearing, but ~25–45 for a "
    "long 6–8h audit). Chapters MUST span the ENTIRE transcript from the first "
    "timestamp to the last — do NOT stop partway. No single chapter may span more "
    "than ~20 minutes: a longer stretch always contains distinct sub-topics, so "
    "break it up — never lump the rest of the meeting into one 'Adjournment' or "
    "'discussion continues' chapter. 'Adjournment' is the brief closing only. Still, "
    "don't split per speaker turn or make a chapter for every short exchange.\n"
    "- Titles must be NEUTRAL and descriptive — name the topic/bill/report, never "
    "characterize tone ('Review of the CACD annual report', not 'tense CACD "
    "grilling'). Use proper names exactly as they appear in the transcript.\n"
    "- start_seconds is the integer second offset (from the timestamps given) where "
    "the chapter begins. The first chapter starts at or near 0.\n\n"
    'Output a JSON array, each item: {"start_seconds": int, "title": str, '
    '"rationale": str}. rationale is one short clause on why the boundary is here. '
    "No prose outside the JSON array."
)


@dataclass
class Chapter:
    start_seconds: int
    title: str
    bill: str | None
    rationale: str | None
    model: str
    confidence: float | None


def _fmt_ts(seconds: int) -> str:
    h, rem = divmod(max(0, seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def build_transcript_text(segments: list[dict], *, max_chars: int = 180_000) -> str:
    """Render segments as timestamped speaker lines for the prompt.

    Each segment dict: ``{start_ms, text, speaker}``. When the full transcript
    exceeds ``max_chars`` (long hearings — a 7.5h one is ~308 KB), it is DOWNSAMPLED
    with an even stride so the kept lines still span the WHOLE hearing. Truncating
    instead would make the model chapter only the beginning (the bug this fixes).
    """
    lines: list[str] = []
    for seg in segments:
        secs = int((seg.get("start_ms") or 0) / 1000)
        speaker = seg.get("speaker") or seg.get("diarization_label") or "Speaker"
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lines.append(f"[{_fmt_ts(secs)} = {secs}s] {speaker}: {text}")
    if not lines:
        return ""
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full
    # Even downsample across the full timeline so the model sees start → end.
    import math

    stride = max(2, math.ceil(len(full) / max_chars))
    sampled = lines[::stride]
    if sampled[-1] != lines[-1]:
        sampled.append(lines[-1])  # always anchor the end so chapters reach it
    text = "\n".join(sampled)
    while len(text) > max_chars and stride < len(lines):
        stride += 1
        sampled = lines[::stride]
        if sampled[-1] != lines[-1]:
            sampled.append(lines[-1])
        text = "\n".join(sampled)
    return text


def parse_chapters(raw: str, *, model: str, transcript_seconds: int | None = None) -> list[Chapter]:
    """Parse + validate the model's JSON into ordered, de-duped chapters.

    Returns ``[]`` on any malformed output (hide-not-fake). Drops items with a
    non-int start or empty title, sorts by start, dedupes identical starts, and
    clamps starts into ``[0, transcript_seconds]`` when known.
    """
    raw = (raw or "").strip()
    if not raw:
        return []
    # Tolerate a ```json fence or leading prose before the array.
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except (ValueError, TypeError):
        return []
    if not isinstance(items, list):
        return []

    out: list[Chapter] = []
    seen_starts: set[int] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        start = it.get("start_seconds")
        title = it.get("title")
        if not isinstance(start, (int, float)) or not isinstance(title, str) or not title.strip():
            continue
        start = int(start)
        if start < 0:
            start = 0
        if transcript_seconds is not None and start > transcript_seconds:
            continue
        if start in seen_starts:
            continue
        seen_starts.add(start)
        title = title.strip()
        bill_m = _BILL_RE.search(title)
        out.append(
            Chapter(
                start_seconds=start,
                title=title,
                bill=bill_m.group(1) if bill_m else None,
                rationale=(it.get("rationale") or None) if isinstance(it.get("rationale"), str) else None,
                model=model,
                confidence=None,
            )
        )
    out.sort(key=lambda c: c.start_seconds)
    return out


def should_escalate(chapters: list[Chapter], *, transcript_seconds: int) -> bool:
    """Opus-escalation conditions (the Haiku failure mode): too few chapters or a
    big un-chaptered gap on a non-trivial transcript."""
    if transcript_seconds < 20 * 60:  # short hearing — don't bother escalating
        return False
    if len(chapters) < 3:
        return True
    starts = [c.start_seconds for c in chapters] + [transcript_seconds]
    return any((b - a) > 30 * 60 for a, b in zip(starts, starts[1:]))


async def _openrouter_complete(model: str, messages: list[dict]) -> str:
    """Default completion via OpenRouter (OpenAI-compatible)."""
    from openai import AsyncOpenAI

    settings = get_settings()
    if not settings.chapter_api_key:
        raise RuntimeError("no chaptering OpenRouter key configured")
    client = AsyncOpenAI(
        base_url=settings.openrouter_base_url, api_key=settings.chapter_api_key
    )
    resp = await client.chat.completions.create(
        model=model, messages=messages, temperature=0, max_tokens=8000,
        extra_body={"provider": {"data_collection": "deny"}},
    )
    return resp.choices[0].message.content or ""


async def segment_chapters(
    hearing, segments: list[dict], *, complete: CompleteFn | None = None
) -> list[Chapter]:
    """Segment one hearing's transcript into chapters. Returns ``[]`` on any failure.

    ``segments`` are dicts ``{start_ms, end_ms, text, speaker}`` in order. ``complete``
    overrides the LLM call (injected in tests).
    """
    if not segments:
        return []

    # Dedup guard (REQUIRED before segmenting, per the chaptering decision doc): a
    # doubled recording replays its agenda and the LLM can land chapters on the
    # duplicate half — so chapter ONLY the clean first copy when flagged. half_index
    # is the segment-count midpoint where the replayed 2nd half begins.
    dub = detect_doubling(segments)
    if dub.flagged:
        boundary = dub.content_boundary_ms
        if boundary is not None:
            kept = [s for s in segments if (s.get("start_ms") or 0) < boundary]
        else:
            kept = segments[: dub.half_index]
        log.warning(
            "chaptering: doubled recording (score=%.2f) — first copy only (%d of %d "
            "segments, boundary=%ss)", dub.score, len(kept), len(segments), (boundary or 0) // 1000,
        )
        segments = kept or segments[: dub.half_index]
        if not segments:
            return []

    settings = get_settings()
    complete = complete or _openrouter_complete
    transcript_seconds = int((segments[-1].get("end_ms") or segments[-1].get("start_ms") or 0) / 1000)

    body = build_transcript_text(segments)
    if not body:
        return []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Transcript:\n\n{body}\n\nReturn the JSON chapter array."},
    ]

    # Long transcripts go straight to Opus; otherwise Sonnet first, escalate on a
    # weak result.
    long_hearing = transcript_seconds > settings.chapter_escalate_hours * 3600
    model = settings.chapter_model_escalation if long_hearing else settings.chapter_model
    try:
        raw = await complete(model, messages)
    except Exception:  # noqa: BLE001 — never break ingest on an LLM error
        log.exception("chaptering: completion failed for %s", getattr(hearing, "id", "?"))
        return []
    chapters = parse_chapters(raw, model=model, transcript_seconds=transcript_seconds)

    # Escalating to the same model only repeats the call (and the spend).
    esc = settings.chapter_model_escalation
    if not long_hearing and esc != model and should_escalate(chapters, transcript_seconds=transcript_seconds):
        log.info("chaptering: escalating %s to %s", getattr(hearing, "id", "?"), esc)
        try:
            raw2 = await complete(esc, messages)
            esc_chapters = parse_chapters(raw2, model=esc, transcript_seconds=transcript_seconds)
            if len(esc_chapters) >= max(3, len(chapters)):
                chapters = esc_chapters
        except Exception:  # noqa: BLE001
            log.exception("chaptering: escalation failed for %s", getattr(hearing, "id", "?"))

    # On a doubled recording the segment trim can't always land cleanly (contiguous
    # segments hide the gap), so copy2's intro may leak a trailing chapter cluster.
    if dub.flagged:
        chapters = _trim_replay_tail(chapters)

    return chapters


def _trim_replay_tail(chapters: list[Chapter]) -> list[Chapter]:
    """Drop a trailing chapter cluster separated from the body by a long (>15min)
    gap — copy2's intro leaking past the segment trim on a doubled recording. The
    body chapters (the clean first copy) are kept."""
    if len(chapters) < 3:
        return chapters
    biggest, idx = max(
        (chapters[i + 1].start_seconds - chapters[i].start_seconds, i)
        for i in range(len(chapters) - 1)
    )
    if biggest >= 15 * 60 and idx >= 1:
        log.info("chaptering: dropped %d trailing replay chapters after a %ds gap",
                 len(chapters) - (idx + 1), biggest)
        return chapters[: idx + 1]
    return chapters


async def chapter_hearing(hearing, db, *, complete: CompleteFn | None = None) -> int:
    """W4 pass: segment a hearing's transcript and persist ``hearing_chapters``.

    Idempotent (DELETE-then-INSERT). Returns the number of chapters written; 0 when
    there's no transcript, no LLM key, or segmentation yields nothing (the consumer
    then falls back to the SLIQ agenda). Does NOT commit — the orchestrator owns the
    transaction. Skips entirely when no OpenRouter key is configured.
    """
    from sqlalchemy import delete, select

    from .models import HearingChapter, TranscriptSegment
    from .platform import get_legislators_by_id

    if not get_settings().chapter_api_key:
        log.info("chaptering: no OpenRouter key; skipping %s", hearing.id)
        return 0

    rows = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing.id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars()
    )
    if not rows:
        return 0

    names = await get_legislators_by_id()
    segments = [
        {
            "start_ms": s.start_ms,
            "end_ms": s.end_ms,
            "text": s.text,
            "speaker": (
                (names.get(str(s.legislator_id)) or {}).get("full_name")
                if s.legislator_id
                else s.diarization_label
            ),
        }
        for s in rows
    ]
    chapters = await segment_chapters(hearing, segments, complete=complete)
    if not chapters:
        return 0

    await db.execute(delete(HearingChapter).where(HearingChapter.hearing_id == hearing.id))
    for i, ch in enumerate(chapters):
        db.add(
            HearingChapter(
                hearing_id=hearing.id,
                idx=i,
                label=ch.title,
                bill=ch.bill,
                offset_s=ch.start_seconds,
                source="llm",
                model=ch.model,
                confidence=ch.confidence,
                rationale=ch.rationale,
            )
        )
    return len(chapters)
