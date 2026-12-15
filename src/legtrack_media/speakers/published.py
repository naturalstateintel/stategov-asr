"""Which speaker names the public transcript may carry (D16 as amended 2026-10-19).

D16 kept every name off public speech. Tal amended it on 2026-10-19, once
speaker ID v2's auto tier measured 0.11% wrong by speech time on the 38-hearing
truth set: a public segment or turn now carries a `speaker` when, and only when,
its name clears one of two bars.

- Verified: corroboration ('verified_auto') or a person ('manual'). Manual labels from the
  2026-06-02 `cluster_bulk` pass are the exception and stay unnamed: that pass
  put one name on whole diarization labels and was wrong (EXP-008), and a label
  it touched can still hold other voices.
- Automatic: speaker ID v2 named it at the auto tier (source_method
  'speaker_v2'; live mode writes only auto-tier names). Served with
  verified=False so the reader marks it as automatic and offers a correction.

Everything else stays unnamed: v1 voice_match / evidence, mixed, unknown, and
the v2 suggest tier (which never reaches a segment). A legislator the platform
cannot resolve right now is left unnamed rather than guessed.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Iterable
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .. import platform
from ..models import ExternalSpeaker, SpeakerConfirmation
from ..schemas import PublishedSpeakerOut

log = logging.getLogger(__name__)

VERIFIED_METHOD = "manual"
AUTO_METHOD = "speaker_v2"
BULK_SOURCE = "cluster_bulk"
LEGISLATOR_DEADLINE_S = 5.0


class SpeakerNamer:
    """Maps a unit's retained attribution to the name the public may see."""

    def __init__(self, bulk_labels: set[str], legislators: dict[uuid.UUID, str],
                 externals: dict[uuid.UUID, str]):
        self.bulk_labels = bulk_labels
        self.legislators = legislators
        self.externals = externals

    def __call__(self, legislator_id: uuid.UUID | None, external_speaker_id: uuid.UUID | None,
                 source_method: str | None, diarization_label: str | None) -> PublishedSpeakerOut | None:
        if source_method == AUTO_METHOD:
            verified = False
        elif source_method == "verified_auto" or (source_method == VERIFIED_METHOD and diarization_label not in self.bulk_labels):
            verified = True
        else:
            return None
        if legislator_id is not None:
            name = self.legislators.get(legislator_id)
        elif external_speaker_id is not None:
            name = self.externals.get(external_speaker_id)
        else:
            return None
        if not name:
            return None
        return PublishedSpeakerOut(name=name, legislator_id=legislator_id, verified=verified,
                                   verification_source=("human" if source_method == VERIFIED_METHOD else "corroborated") if verified else None)


async def load_namer(db: AsyncSession, hearing_id: uuid.UUID, segments: Iterable[Any]) -> SpeakerNamer:
    eligible = [s for s in segments if s.source_method in (VERIFIED_METHOD, "verified_auto", AUTO_METHOD)]
    if not eligible:
        return SpeakerNamer(set(), {}, {})
    bulk = set((await db.execute(
        select(SpeakerConfirmation.diarization_label).where(
            SpeakerConfirmation.hearing_id == hearing_id,
            SpeakerConfirmation.detail["source"].astext == BULK_SOURCE,
        ))).scalars())

    legislators: dict[uuid.UUID, str] = {}
    leg_ids = {s.legislator_id for s in eligible if s.legislator_id is not None}
    if leg_ids:
        try:
            by_id = await asyncio.wait_for(platform.get_legislators_by_id(), LEGISLATOR_DEADLINE_S)
        except Exception:
            log.warning("published speakers: legislator names unavailable for %s", hearing_id, exc_info=True)
            by_id = {}
        for lid in leg_ids:
            name = (by_id.get(str(lid)) or {}).get("full_name")
            if name and name.strip():
                legislators[lid] = name.strip()

    externals: dict[uuid.UUID, str] = {}
    ext_ids = {s.external_speaker_id for s in eligible if s.external_speaker_id is not None}
    if ext_ids:
        rows = await db.execute(select(ExternalSpeaker.id, ExternalSpeaker.display_name)
                                .where(ExternalSpeaker.id.in_(ext_ids)))
        externals = {i: n.strip() for i, n in rows if n and n.strip()}
    return SpeakerNamer(bulk, legislators, externals)
