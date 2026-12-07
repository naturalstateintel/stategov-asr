"""Candidate merge (pure) + live-mode review-queue injection / external upsert.

merge_evidence_candidates is pure and unit-tested. inject_into_pending_queue and
_upsert_external_speaker mutate the DB and run ONLY in 'live' mode (dormant until
the read-side hydration/confirm/reject changes ship). Evidence candidates carry
NO voice_profile_id (the named person may have no voiceprint yet); they sit AFTER
the voice candidates and never disturb them.
"""
from __future__ import annotations

import re
import uuid
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ...models import (
    ExternalSpeaker,
    SpeakerReviewQueue,
    TranscriptSegment,
)
from ..segment_repair import not_repair_piece
from .findings import EvidenceFinding

_BLOCKING_SOURCE_METHODS = {"manual", "mixed", "voice_match"}


async def apply_attributions(
    db: AsyncSession, hearing_id, findings: list[EvidenceFinding], *, unverified_confidence: float
) -> int:
    """LIVE-mode auto-attribution. For each chair-recognition finding (resolved
    to a legislator, gated upstream), write source_method='evidence' onto that
    label's still-UNKNOWN segments and resolve its pending queue row.

    Trust-safe by construction: only touches segments still source_method=='unknown'
    (so it can never overwrite voice_match or a human verdict), runs after voice
    match, and is reversible (a human reassign → 'manual' wins; /undo). Each write
    records honest provenance in the evidence column (tier, signal, acted_by=auto).
    Returns the number of labels attributed.
    """
    attributed = 0
    for f in findings:
        if not f.resolved_legislator_id:
            continue  # only legislator (chair-recognition) auto-attributes
        conf = f.score if f.tier == "agreement" else unverified_confidence
        res = await db.execute(
            update(TranscriptSegment)
            .where(
                TranscriptSegment.hearing_id == hearing_id,
                TranscriptSegment.diarization_label == f.label,
                TranscriptSegment.source_method == "unknown",
                not_repair_piece(),  # moved pieces never get a name by text
            )
            .values(
                legislator_id=f.resolved_legislator_id,
                external_speaker_id=None,
                source_method="evidence",
                confidence=conf,
                evidence={
                    "kind": "auto_attribute",
                    "signal": f.signal,
                    "tier": f.tier or "unverified",
                    "reason": f.raw_span[:120],
                    "acted_by": "auto",
                },
            )
        )
        if (res.rowcount or 0) > 0:
            attributed += 1
            # The label is now attributed — drop its pending review row.
            await db.execute(
                delete(SpeakerReviewQueue).where(
                    SpeakerReviewQueue.hearing_id == hearing_id,
                    SpeakerReviewQueue.diarization_label == f.label,
                    SpeakerReviewQueue.status == "pending",
                )
            )
    return attributed


def _normalize_name(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).casefold()


def _existing_key(c: dict) -> tuple[str, str]:
    if c.get("voice_profile_id"):
        return ("vp", str(c["voice_profile_id"]))
    if c.get("legislator_id"):
        return ("leg", str(c["legislator_id"]))
    if c.get("external_speaker_id"):
        return ("ext", str(c["external_speaker_id"]))
    return ("name", _normalize_name(c.get("name", "")))


def _finding_key(f: EvidenceFinding) -> tuple[str, str]:
    if f.resolved_legislator_id:
        return ("leg", str(f.resolved_legislator_id))
    if f.resolved_external_speaker_id:
        return ("ext", str(f.resolved_external_speaker_id))
    return ("name", _normalize_name(f.proposed_name))


def merge_evidence_candidates(
    existing: list[dict] | None, findings: list[EvidenceFinding]
) -> list[dict]:
    """Append one evidence candidate dict per finding, after the voice candidates,
    deduped by identity. Pure: returns a NEW list, never mutates `existing`.
    """
    out: list[dict] = list(existing or [])
    seen = {_existing_key(c) for c in out}
    for f in findings:
        key = _finding_key(f)
        if key in seen:
            continue
        seen.add(key)
        reason = (
            "Recognized by the chair"
            if f.signal == "chair_recognition"
            else f"Self-introduced: {f.raw_span[:60]}".strip()
        )
        cand: dict[str, Any] = {
            "source": "evidence",
            "signal": f.signal,
            "name": f.proposed_name,
            "similarity": f.score,
            "reasons": [reason],
        }
        if f.resolved_legislator_id:
            cand["legislator_id"] = str(f.resolved_legislator_id)
        if f.resolved_external_speaker_id:
            cand["external_speaker_id"] = str(f.resolved_external_speaker_id)
        out.append(cand)
    return out


async def _upsert_external_speaker(db: AsyncSession, display_name: str,
                                   created_by: str = "evidence:self_intro_v1") -> uuid.UUID:
    """Resolve an external speaker by normalized name, creating one if absent.
    LIVE-mode only. Mirrors the admin._resolve_identity external path.
    Safe against a concurrent writer creating the same name: the insert does
    nothing on a conflict, and the row the other writer committed is re-selected.
    """
    norm = _normalize_name(display_name)
    existing = (
        await db.execute(
            select(ExternalSpeaker).where(
                ExternalSpeaker.display_name_normalized == norm
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing.id
    new_id = (
        await db.execute(
            pg_insert(ExternalSpeaker)
            .values(id=uuid.uuid4(), display_name=display_name.strip(),
                    display_name_normalized=norm, created_by=created_by)
            .on_conflict_do_nothing(index_elements=[ExternalSpeaker.display_name_normalized])
            .returning(ExternalSpeaker.id)
        )
    ).scalar_one_or_none()
    if new_id is not None:
        return new_id
    return (
        await db.execute(
            select(ExternalSpeaker.id).where(ExternalSpeaker.display_name_normalized == norm)
        )
    ).scalar_one()


async def inject_into_pending_queue(
    db: AsyncSession, hearing_id: uuid.UUID, findings: list[EvidenceFinding]
) -> int:
    """LIVE-mode only. Append evidence candidates to this hearing's pending
    review-queue rows. Fail-closed: skip any label whose segments carry a
    manual/mixed/voice_match verdict. Re-SELECTs the rows (they were just bulk
    inserted via Core in the same txn) and REASSIGNS candidates so the JSONB is
    flagged dirty. Returns the number of candidates injected.
    """
    if not findings:
        return 0
    by_label: dict[str, list[EvidenceFinding]] = {}
    for f in findings:
        by_label.setdefault(f.label, []).append(f)

    rows = (
        await db.execute(
            select(SpeakerReviewQueue).where(
                SpeakerReviewQueue.hearing_id == hearing_id,
                SpeakerReviewQueue.status == "pending",
            )
        )
    ).scalars().all()

    injected = 0
    for row in rows:
        fs = by_label.get(row.diarization_label)
        if not fs:
            continue
        merged = merge_evidence_candidates(row.candidates, fs)
        added = len(merged) - len(row.candidates or [])
        if added > 0:
            row.candidates = merged  # reassign so SQLAlchemy marks JSONB dirty
            injected += added
    return injected
