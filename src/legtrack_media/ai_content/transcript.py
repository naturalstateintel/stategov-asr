"""The transcript the AI passes read: the PUBLIC one, numbered.

Both passes see exactly what the public reader sees (the dedup trim, and only
names that clear the D16b publish bar). One step stricter for the prompt: a
segment is labelled with a name only after human verification or independent corroboration. Automatic
(speaker ID v2) names are public but marked automatic, and an AI title or
recap sentence must never turn an automatic guess into a stated fact, so the
model sees those segments as "Unidentified speaker X".

The real name behind every other attributed segment (automatic, or a voice
match below the publish bar) is kept off the prompt but carried as
`police_name`, so the gates can reject an AI title or sentence that names an
unverified speaker, as the legacy gate did.

Segments are numbered by position, "[i] m:ss Speaker: text" (the segment's
start in the recording), and the model may only cite those numbers. The gates rebuild everything a reader sees from the real
segment behind each number.
"""
from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .. import platform
from ..dedup import trim_to_content
from ..models import ExternalSpeaker, Hearing, TranscriptSegment
from ..speakers.published import load_namer

_WS = re.compile(r"\s+")


def collapse(text: str) -> str:
    return _WS.sub(" ", text or "").strip()


def unidentified_label(diarization_label: str | None) -> str:
    """Same wording as the apps: 'Unidentified speaker A'."""
    tag = re.sub(r"^speaker[\s_-]*", "", (diarization_label or ""), flags=re.I).strip()
    return f"Unidentified speaker {tag}" if tag else "Unidentified speaker"


def clock(ms: int) -> str:
    """Recording time as m:ss or h:mm:ss. The prompt shows each segment's start
    so the model can size a moment; without it, long hearings lost most
    proposals to the span bounds."""
    total = max(0, int(ms or 0)) // 1000
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@dataclass
class PromptSegment:
    num: int  # position in the numbered prompt
    idx: int  # transcript_segments.idx (what citations and moments store)
    start_ms: int
    end_ms: int
    text: str
    label: str  # what the model sees before the colon
    # Identity, filled only for verified segments (the moments chip gate).
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    source_method: str = "unknown"
    verified_name: str | None = None
    # The real name of an unverified attribution. Never shown to the model;
    # used only to reject AI text that names this speaker.
    police_name: str | None = None


@dataclass
class PromptTranscript:
    hearing_id: uuid.UUID
    title: str
    segments: dict[int, PromptSegment]
    text: str  # the numbered block, sent first and cached


NameLookup = Callable[[uuid.UUID | None, uuid.UUID | None], str | None]


def fold_segments(rows: list, namer, any_name: NameLookup | None = None) -> PromptTranscript:
    """Pure fold of trimmed segment rows plus a namer into the numbered prompt.
    `any_name` resolves an identity regardless of how it was attributed.
    Exposed for tests."""
    by_num: dict[int, PromptSegment] = {}
    lines: list[str] = []
    for i, s in enumerate(rows):
        text = collapse(s.text)
        if not text:
            continue
        published = namer(s.legislator_id, s.external_speaker_id, s.source_method, s.diarization_label)
        if published is not None and published.verified:
            seg = PromptSegment(
                num=i, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=text,
                label=published.name,
                legislator_id=s.legislator_id,
                external_speaker_id=None if s.legislator_id is not None else s.external_speaker_id,
                source_method=s.source_method,
                verified_name=published.name,
            )
        else:
            police = published.name if published is not None else None
            if police is None and any_name is not None:
                police = any_name(s.legislator_id, s.external_speaker_id)
            seg = PromptSegment(
                num=i, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=text,
                label=unidentified_label(s.diarization_label),
                police_name=police,
            )
        by_num[i] = seg
        lines.append(f"[{i}] {clock(s.start_ms)} {seg.label}: {text}")
    return PromptTranscript(hearing_id=uuid.UUID(int=0), title="", segments=by_num, text="\n".join(lines))


async def load_prompt_transcript(db: AsyncSession, hearing: Hearing) -> PromptTranscript:
    rows = list(
        (
            await db.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.hearing_id == hearing.id)
                .order_by(TranscriptSegment.idx.asc())
            )
        ).scalars()
    )
    rows = trim_to_content(rows, hearing.duration_ms, hearing.post_processing_flags)
    namer = await load_namer(db, hearing.id, rows)
    pt = fold_segments(rows, namer, await load_any_name(db, rows))
    pt.hearing_id = hearing.id
    pt.title = hearing.title or ""
    header = f"HEARING: {collapse(pt.title)} ({hearing.date.isoformat() if hearing.date else 'date unknown'})"
    pt.text = f"{header}\nTRANSCRIPT (each segment is numbered like [12], then its start time in the recording):\n{pt.text}"
    return pt


async def load_any_name(db: AsyncSession, rows: list) -> NameLookup:
    """Names for every attributed identity, for the gates' name police. Raises
    when legislator names cannot be read, so the hearing is retried later
    rather than gated without its police."""
    leg_ids = {s.legislator_id for s in rows if s.legislator_id is not None}
    ext_ids = {s.external_speaker_id for s in rows if s.external_speaker_id is not None}
    legislators: dict[uuid.UUID, str] = {}
    if leg_ids:
        by_id = await asyncio.wait_for(platform.get_legislators_by_id(), 10.0)
        for lid in leg_ids:
            name = (by_id.get(str(lid)) or {}).get("full_name")
            if name and name.strip():
                legislators[lid] = name.strip()
    externals: dict[uuid.UUID, str] = {}
    if ext_ids:
        res = await db.execute(
            select(ExternalSpeaker.id, ExternalSpeaker.display_name).where(ExternalSpeaker.id.in_(ext_ids))
        )
        externals = {i: n.strip() for i, n in res if n and n.strip()}

    def lookup(legislator_id: uuid.UUID | None, external_speaker_id: uuid.UUID | None) -> str | None:
        if legislator_id is not None:
            return legislators.get(legislator_id)
        if external_speaker_id is not None:
            return externals.get(external_speaker_id)
        return None

    return lookup
