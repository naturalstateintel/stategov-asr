"""Cross-hearing voice library for speaker-ID v2 (table voice_library_v2).

One row per (identity, hearing), or per (identity, ref) for voices enrolled from
archived video that has no prod hearing: the trimmed centroid of that identity's anchor
turns in that hearing (weak rule: a self-intro, agreeing families, or a single
text cue such as a verified LLM claim). A person's library entry is the mean of their
per-hearing centroids after dropping any hearing whose centroid disagrees with
the person's other hearings (catches a hearing whose evidence is systematically
wrong). Lookups always exclude the hearing being named and its twins (re-ingests
of the same video: same sliq_content_id, or linked by superseded_by_hearing_id),
so a hearing never vouches for itself. Vectors live only in our own Postgres.

A row built from a single anchor turn ("single" row) is weaker evidence, so it
only counts when it agrees with the person's other rows (XS), and a person known
only from single rows needs two of them that agree (XH).
"""
from __future__ import annotations

import uuid
from collections import defaultdict

import numpy as np
from sqlalchemy import delete, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ...models import Hearing, SpeakerV2Turn, VoiceLibraryV2
from .fusion import unit

XH = 0.5  # min cosine of one hearing's centroid to the mean of the person's others
XS = 0.6  # min cosine of a single-anchor-turn row to the mean of the person's others
MAX_TWIN_ROUNDS = 5


def entries_from(per: dict[str, dict[str, np.ndarray]], exclude: str | set[str] | None = None,
                 xh: float = XH, multi: bool = False,
                 single: set[tuple[str, str]] | frozenset = frozenset(), origins: dict | None = None) -> dict[str, np.ndarray]:
    """identity -> unit centroid, without hearing(s) `exclude`. With >= 3 hearings, any
    hearing whose centroid sits below `xh` against the mean of the rest is dropped.
    `single` holds the (identity, hearing) rows built from one anchor turn: such a row
    must sit at `XS` or more against the mean of the person's other rows, and a person
    with only single rows needs two that agree at `xh`.
    multi=True keeps the surviving per-hearing rows plus their mean, stacked."""
    skip = {exclude} if isinstance(exclude, str) else set(exclude or ())
    out = {}
    for n, hs in per.items():
        rows = [(h, c) for h, c in hs.items() if h not in skip]
        if len(rows) >= 2 and any((n, h) in single for h, _ in rows):
            cm = np.stack([c for _, c in rows])
            rows = [(h, c) for j, (h, c) in enumerate(rows)
                    if (n, h) not in single or float(c @ unit(np.delete(cm, j, 0).mean(0))) >= XS]
        if rows and all((n, h) in single for h, _ in rows) and (
                len(rows) < 2 or (len(rows) == 2 and float(rows[0][1] @ rows[1][1]) < xh)):
            continue
        items = [c for _, c in rows]
        if not items:
            continue
        if len(items) >= 3:
            cm = np.stack(items)
            rows = [row for j, row in enumerate(rows) if float(cm[j] @ unit(np.delete(cm, j, 0).mean(0))) >= xh]
            good = [v for _, v in rows]
            if not good:
                continue
        else:
            good = items
        if origins is not None and (len(rows) >= 2 or (n, rows[0][0]) not in single):
            origins[n] = sorted(h for h, _ in rows)
        out[n] = np.stack([*good, unit(np.mean(good, 0))]) if multi else unit(np.mean(good, 0))
    return out


class LibraryStore:
    """DB access for the library and the per-turn result table. Touches only
    voice_library_v2 and speaker_v2_turns."""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.origins: dict[str, list[str]] = {}
        self.single: set[tuple[str, str]] = set()  # (identity, row key) built from one anchor turn

    async def load(self) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, tuple[str, str | None]]]:
        rows = (await self.db.execute(select(
            VoiceLibraryV2.identity_key, VoiceLibraryV2.hearing_id, VoiceLibraryV2.ref,
            VoiceLibraryV2.centroid, VoiceLibraryV2.display_name, VoiceLibraryV2.legislator_id,
            VoiceLibraryV2.n_turns, VoiceLibraryV2.source,
        ))).all()
        per: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        names: dict[str, tuple[str, str | None]] = {}
        self.single = set()
        for key, hid, ref, cen, disp, lid, nt, source in rows:
            v = np.asarray(cen, np.float32)
            if v.ndim == 1 and v.size and np.all(np.isfinite(v)):
                # Archive rows have no prod hearing; their ref never matches a
                # hearing id, so leave-one-hearing-out always keeps them.
                rk = str(hid) if hid else f"ref:{ref}"
                per[key][rk] = unit(v)
                names[key] = (disp, str(lid) if lid else None)
                if (nt or 0) < 2 and source not in ("archive", "research", "human"):
                    self.single.add((key, rk))
        return dict(per), names

    async def twins(self, hearing_id: uuid.UUID | str) -> set[str]:
        """The hearing plus every re-ingest of the same video: hearings sharing a
        sliq_content_id or linked by superseded_by_hearing_id (either direction),
        followed transitively."""
        group: set[str] = {str(hearing_id)}
        sliq: set[str] = set()
        for _ in range(MAX_TWIN_ROUNDS):
            ids = [uuid.UUID(h) for h in group]
            conds = [Hearing.id.in_(ids), Hearing.superseded_by_hearing_id.in_(ids)]
            if sliq:
                conds.append(Hearing.sliq_content_id.in_(sorted(sliq)))
            rows = (await self.db.execute(select(
                Hearing.id, Hearing.sliq_content_id, Hearing.superseded_by_hearing_id,
            ).where(or_(*conds)))).all()
            new_group, new_sliq = set(group), set(sliq)
            for hid, sl, sup in rows:
                new_group.add(str(hid))
                if sup:
                    new_group.add(str(sup))
                if sl:
                    new_sliq.add(sl)
            if new_group == group and new_sliq == sliq:
                break
            group, sliq = new_group, new_sliq
        return group

    async def entries(self, exclude_hearing: uuid.UUID | str | None,
                      multi: bool = False) -> tuple[dict[str, np.ndarray], dict]:
        skip = await self.twins(exclude_hearing) if exclude_hearing else set()
        per, names = await self.load()
        return entries_from(per, skip, multi=multi, single=self.single, origins=self.origins), names

    async def replace_hearing_anchors(self, hearing_id: uuid.UUID, rows: list[dict]) -> None:
        """This hearing's anchor centroids replace any earlier run's. Rows from
        other sources (e.g. source='research', seeded offline) are kept, and an
        anchor row for an identity they already cover is skipped."""
        await self.db.execute(delete(VoiceLibraryV2).where(
            VoiceLibraryV2.hearing_id == hearing_id, VoiceLibraryV2.source == "anchor"))
        if rows:
            await self.db.execute(
                pg_insert(VoiceLibraryV2.__table__).on_conflict_do_nothing(
                    constraint="uq_voice_library_v2_key"), rows)

    async def replace_turns(self, hearing_id: uuid.UUID, rows: list[dict]) -> None:
        await self.db.execute(delete(SpeakerV2Turn).where(SpeakerV2Turn.hearing_id == hearing_id))
        if rows:
            await self.db.execute(SpeakerV2Turn.__table__.insert(), rows)
