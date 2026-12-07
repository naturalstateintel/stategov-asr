"""Segment boundary repair for stored transcripts (worker pass, before naming).

A diarized segment can begin with the last words of the previous speaker or end
with the first words of the next one. This pass reads the stored per-word times
(`transcript_segments.words`) and our own copy of the audio, runs the word-level
repair in word_speakers.py, and turns each relabelled run of words into its own
segment.

Modes (config `segment_repair_mode`):
- off: nothing.
- shadow: proposed cuts go to post_processing_flags["segment_repair"] only.
- live: segments are split the way the admin sub-segment split does (idx shift,
  real word times, turn rebuild). A moved piece takes its new speaker's
  diarization label but no name: source_method 'unknown', no legislator or
  external speaker, evidence {"segment_repair": ...}. Naming passes skip such
  pieces (`not_repair_piece`), so moved words never get a new name, and they
  are never used for voice vectors or enrollment.

A hearing with any human speaker verdict (a manual or mixed segment, or a
speaker_confirmations row other than the automated re-match log) is skipped
whole. A segment whose stored text no
longer matches its words (entity corrections, edits) is left unsplit.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import exists, not_, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import session_scope
from ..models import SpeakerConfirmation, TranscriptSegment
from .segment_split import shift_segments_after
from .turns import rebuild_turns_for_hearing
from .word_speakers import Params, Segmentation, repair

log = logging.getLogger("media.segment_repair")

FLAG_KEY = "segment_repair"
EVIDENCE_KEY = "segment_repair"
HUMAN_METHODS = ("manual", "mixed")
MIN_WORD_COVERAGE = 0.9  # share of segments that must carry stored words
MAX_PROPOSALS = 400      # cap on proposals kept in the shadow flag
VERSION = 1


def not_repair_piece():
    """SQL filter: segments that are not moved pieces. Every automated naming
    write ANDs this in, so a moved piece is never named by voice or text."""
    ev = TranscriptSegment.evidence
    return or_(ev.is_(None), not_(ev.has_key(EVIDENCE_KEY)))


def is_repair_piece(evidence: Any) -> bool:
    return isinstance(evidence, dict) and EVIDENCE_KEY in evidence


@dataclass
class Piece:
    w0: int        # word range [w0, w1) inside the segment's stored words
    w1: int
    label: str
    moved: bool
    side: str = ""
    votes: dict | None = None


@dataclass
class SegmentPlan:
    idx: int
    pieces: list[Piece]


def _norm(s: str) -> str:
    return " ".join((s or "").split())


def flatten(segments: list[Any]) -> tuple[dict[str, list], list[tuple[int, int | None]]]:
    """Stored segments -> the word arrays repair() takes, plus each word's owner
    (segment position, word index or None). A segment without stored words
    stands in as one pseudo-word: one word never moves, but it still separates
    its neighbours. An unlabelled segment gets a label no other segment has."""
    cols: dict[str, list] = {"starts": [], "ends": [], "texts": [], "labels": [], "units": []}
    owner: list[tuple[int, int | None]] = []
    for pos, s in enumerate(segments):
        label = s.diarization_label or f"?{s.idx}"
        words = s.words or []
        if words:
            for k, w in enumerate(words):
                cols["starts"].append(int(w["start_ms"]) / 1000)
                cols["ends"].append(int(w["end_ms"]) / 1000)
                cols["texts"].append(str(w.get("text") or ""))
                cols["labels"].append(label)
                cols["units"].append(int(s.idx))
                owner.append((pos, k))
        else:
            cols["starts"].append(int(s.start_ms) / 1000)
            cols["ends"].append(int(s.end_ms) / 1000)
            cols["texts"].append(s.text or "")
            cols["labels"].append(label)
            cols["units"].append(int(s.idx))
            owner.append((pos, None))
    return cols, owner


def plan_splits(segments: list[Any], owner: list[tuple[int, int | None]], new_labels: list[str],
                changes: list[Any]) -> tuple[list[SegmentPlan], dict[str, int]]:
    """Per segment, the runs of words that now carry a different label. Returns
    the plans and counts of what was left alone and why."""
    skipped = {"text_mismatch": 0, "human": 0, "pseudo": 0}
    by_seg: dict[int, list[tuple[int, str]]] = {}
    for (pos, k), lb in zip(owner, new_labels, strict=True):
        if k is not None:
            by_seg.setdefault(pos, []).append((k, lb))
    # change evidence per first word (global index) of each moved span
    ev_at: dict[tuple[int, int], Any] = {}
    for c in changes:
        pos, k = owner[c.i0]
        if k is not None:
            ev_at[(pos, k)] = c
    plans: list[SegmentPlan] = []
    for pos, s in enumerate(segments):
        orig = s.diarization_label or f"?{s.idx}"
        seq = by_seg.get(pos)
        if not seq or all(lb == orig for _, lb in seq):
            continue
        if any(lb.startswith("?") for _, lb in seq) or orig.startswith("?"):
            skipped["pseudo"] += 1
            continue
        if (s.source_method or "") in HUMAN_METHODS:
            skipped["human"] += 1
            continue
        words = s.words or []
        if s.text_corrections or _norm(s.text) != _norm(" ".join(str(w.get("text") or "") for w in words)):
            skipped["text_mismatch"] += 1
            continue
        pieces: list[Piece] = []
        for k, lb in seq:
            if pieces and pieces[-1].label == lb:
                pieces[-1].w1 = k + 1
                continue
            c = ev_at.get((pos, k))
            pieces.append(Piece(k, k + 1, lb, lb != orig, side=c.side if c else "",
                                votes=dict(c.evidence) if c else None))
        plans.append(SegmentPlan(int(s.idx), pieces))
    return plans, skipped


def _bounds(seg: Any, pieces: list[Piece]) -> list[tuple[int, int]]:
    """(start_ms, end_ms) per piece: contiguous, cut at the next piece's first word."""
    words = seg.words
    cuts = [min(max(int(words[p.w0]["start_ms"]), int(seg.start_ms)), int(seg.end_ms)) for p in pieces[1:]]
    edges = [int(seg.start_ms), *cuts, int(seg.end_ms)]
    return [(edges[i], max(edges[i], edges[i + 1])) for i in range(len(pieces))]


def proposals(segments_by_idx: dict[int, Any], plans: list[SegmentPlan]) -> list[dict]:
    out = []
    for plan in plans:
        seg = segments_by_idx[plan.idx]
        for p, (a, b) in zip(plan.pieces, _bounds(seg, plan.pieces), strict=True):
            if not p.moved:
                continue
            words = seg.words[p.w0:p.w1]
            out.append({
                "idx": plan.idx, "from": seg.diarization_label, "to": p.label, "side": p.side,
                "start_ms": a, "end_ms": b, "words": len(words),
                "text": " ".join(str(w.get("text") or "") for w in words)[:160],
                "votes": p.votes,
            })
    return out


async def apply_plans(db: AsyncSession, hearing_id: uuid.UUID, segments_by_idx: dict[int, Any],
                      plans: list[SegmentPlan]) -> int:
    """Split segments per plan, highest idx first so earlier plans keep their idx.
    Does not commit. Returns the number of rows added."""
    added = 0
    for plan in sorted(plans, key=lambda p: -p.idx):
        seg = segments_by_idx[plan.idx]
        n = len(plan.pieces) - 1
        await shift_segments_after(db, hearing_id, plan.idx, n)
        bounds = _bounds(seg, plan.pieces)
        main = next((i for i, p in enumerate(plan.pieces) if not p.moved), 0)
        inherited = {
            "diarization_label": seg.diarization_label, "legislator_id": seg.legislator_id,
            "external_speaker_id": seg.external_speaker_id, "confidence": seg.confidence,
            "source_method": seg.source_method, "evidence": seg.evidence,
        }
        rows = []
        for i, (p, (a, b)) in enumerate(zip(plan.pieces, bounds, strict=True)):
            words = seg.words[p.w0:p.w1]
            vals: dict[str, Any] = {
                "idx": plan.idx + i, "start_ms": a, "end_ms": b, "words": words,
                "text": " ".join(str(w.get("text") or "") for w in words),
                "text_corrections": None, "turn_id": None,
            }
            if p.moved:
                vals.update(diarization_label=p.label, legislator_id=None, external_speaker_id=None,
                            confidence=None, source_method="unknown",
                            evidence={EVIDENCE_KEY: {"v": VERSION, "source_idx": plan.idx,
                                                     "from_label": seg.diarization_label,
                                                     "side": p.side, "votes": p.votes}})
            else:
                vals.update(inherited)
            rows.append(vals)
        # The original row becomes the main piece first, freeing its slot.
        await db.execute(update(TranscriptSegment).where(TranscriptSegment.id == seg.id).values(**rows[main]))
        others = [{"hearing_id": hearing_id, **r} for i, r in enumerate(rows) if i != main]
        if others:
            await db.execute(TranscriptSegment.__table__.insert(), others)
        added += n
    return added


async def skip_reason(db: AsyncSession, hearing_id: uuid.UUID) -> str | None:
    human = await db.scalar(select(exists().where(
        TranscriptSegment.hearing_id == hearing_id,
        TranscriptSegment.source_method.in_(HUMAN_METHODS))))
    if human:
        return "human_verdicts"
    # Every confirmation row is a person's action except the automated re-match log.
    confirmed = await db.scalar(select(exists().where(
        SpeakerConfirmation.hearing_id == hearing_id, SpeakerConfirmation.action != "rematch")))
    if confirmed:
        return "human_confirmations"
    repaired = await db.scalar(select(exists().where(
        TranscriptSegment.hearing_id == hearing_id, not_(not_repair_piece()))))
    if repaired:
        return "already_repaired"
    return None


async def _load(db: AsyncSession, hearing_id: uuid.UUID) -> list[Any]:
    return list((await db.execute(
        select(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing_id)
        .order_by(TranscriptSegment.idx.asc())
    )).scalars())


def _snapshot(segments: list[Any]) -> list[tuple]:
    return [(int(s.idx), s.diarization_label, s.source_method, int(s.start_ms), int(s.end_ms), s.text)
            for s in segments]


async def write_flags(db: AsyncSession, hearing_id: uuid.UUID, stats: dict) -> None:
    await db.execute(text(
        "UPDATE hearings SET post_processing_flags = "
        "COALESCE(post_processing_flags, '{}'::jsonb) || CAST(:flags AS jsonb) WHERE id=:id"
    ), {"id": hearing_id, "flags": json.dumps({FLAG_KEY: stats}, default=str)})


class _LazyCentroids(Mapping):
    """Label -> unit ECAPA centroid, computed only for labels a long span needs.
    A label's centroid comes from the middles of its 3 s+ segments (the 40
    longest)."""

    def __init__(self, spans_by_label: dict[str, list[tuple[float, float]]],
                 embed: Callable[[list[tuple[float, float]]], np.ndarray]):
        self._spans = spans_by_label
        self._embed = embed
        self._cache: dict[str, np.ndarray | None] = {}

    def _get(self, label: str) -> np.ndarray | None:
        if label not in self._cache:
            ivs = self._spans.get(label) or []
            vs = self._embed(ivs) if ivs else np.zeros((0, 1))
            ok = vs[np.linalg.norm(vs, axis=1) > 0] if len(vs) else vs
            if len(ok):
                c = ok.mean(0)
                self._cache[label] = c / np.linalg.norm(c)
            else:
                self._cache[label] = None
        return self._cache[label]

    def __getitem__(self, label: str) -> np.ndarray:
        v = self._get(label)
        if v is None:
            raise KeyError(label)
        return v

    def __contains__(self, label: object) -> bool:
        return isinstance(label, str) and self._get(label) is not None

    def __iter__(self) -> Iterator[str]:
        return iter(self._spans)

    def __len__(self) -> int:
        return len(self._spans)


def label_spans(segments: list[Any]) -> dict[str, list[tuple[float, float]]]:
    by: dict[str, list[tuple[float, float]]] = {}
    for s in segments:
        a, b = int(s.start_ms) / 1000, int(s.end_ms) / 1000
        if s.diarization_label and b - a >= 3.0:
            by.setdefault(s.diarization_label, []).append((a + 0.5, b - 0.5))
    return {k: sorted(v, key=lambda x: x[0] - x[1])[:40] for k, v in by.items()}


def ecapa_embedder(wav: np.ndarray) -> Callable[[list[tuple[float, float]]], np.ndarray] | None:
    """(start, end) intervals -> unit ECAPA vectors (zeros when too short),
    same recipe as speaker-ID v2 turn vectors. None when the encoder is missing."""
    from .embeddings import EMBEDDING_DIM, _get_classifier
    from .v2.turn_embed import embed_waveform

    clf = _get_classifier()
    if clf is None:
        return None

    def embed(ivs: list[tuple[float, float]]) -> np.ndarray:
        turns = [(k, int(a * 1000), int(b * 1000)) for k, (a, b) in enumerate(ivs)]
        tv = embed_waveform(wav, turns, clf)
        out = np.zeros((len(ivs), EMBEDDING_DIM), np.float32)
        for k, v in tv.items():
            out[k] = v
        return out

    return embed


def compute(segments: list[Any], seg: Segmentation, embed=None, params: Params | None = None):
    """Pure part: stored segments + segmentation -> (plans, skipped, changes)."""
    cols, owner = flatten(segments)
    if len(owner) < 2:
        return [], {}, []
    cen = _LazyCentroids(label_spans(segments), embed) if embed else None
    labels, changes = repair(cols["starts"], cols["ends"], cols["texts"], cols["labels"], cols["units"],
                             seg, embed=embed, centroids=cen, p=params)
    plans, skipped = plan_splits(segments, owner, labels, changes)
    return plans, skipped, changes


def _load_audio(audio_url: str) -> np.ndarray:
    from .embeddings import _download_audio
    from .v2.turn_embed import _decode

    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "media-audio"
    return _decode(str(_download_audio(audio_url, tmp)))


def _segmentation(wav: np.ndarray, model_dir: str) -> Segmentation:
    from .word_speakers import ensure_model

    path = ensure_model(model_dir)
    return Segmentation.run(wav, path, threads=max(1, min(8, os.cpu_count() or 1)))


async def run_segment_repair(hearing: Any, mode: str, *, model_dir: str = "./models/segmentation",
                             wav: np.ndarray | None = None, seg: Segmentation | None = None,
                             embed: Callable | bool | None = True, params: Params | None = None) -> dict:
    """Run the repair on one hearing in its own sessions. Returns the telemetry
    written to post_processing_flags["segment_repair"]. `wav`, `seg` and
    `embed` are injectable (tests); embed=False skips ECAPA, so long spans stay."""
    if mode not in ("shadow", "live"):
        return {"mode": mode}
    t0 = time.monotonic()
    stats: dict[str, Any] = {"mode": mode, "v": VERSION, "params": asdict(params or Params())}
    async with session_scope() as db:
        reason = await skip_reason(db, hearing.id)
        segments = await _load(db, hearing.id) if reason is None else []
    if reason is None:
        with_text = [s for s in segments if (s.text or "").strip()]
        covered = sum(1 for s in with_text if s.words)
        if not with_text or covered < MIN_WORD_COVERAGE * len(with_text):
            reason = "no_words"
    if reason is not None:
        stats.update(status="skipped", reason=reason)
        async with session_scope() as db:
            await write_flags(db, hearing.id, stats)
        return stats

    if seg is None or (embed is True and wav is None):
        wav = await asyncio.to_thread(_load_audio, hearing.audio_url) if wav is None else wav
    if seg is None:
        seg = await asyncio.to_thread(_segmentation, wav, model_dir)
    if embed is True:
        embed = await asyncio.to_thread(ecapa_embedder, wav)
    elif embed is False:
        embed = None
    plans, skipped, changes = await asyncio.to_thread(compute, segments, seg, embed, params)

    by_idx = {int(s.idx): s for s in segments}
    props = proposals(by_idx, plans)
    stats.update(
        segments=len(segments), changes=len(changes), segments_split=len(plans),
        pieces_moved=len(props), words_moved=sum(p["words"] for p in props),
        seconds_moved=round(sum(p["end_ms"] - p["start_ms"] for p in props) / 1000, 1),
        skipped=skipped,
    )
    if mode == "shadow":
        stats.update(status="proposed", proposals=props[:MAX_PROPOSALS])
        stats["seconds"] = round(time.monotonic() - t0, 1)
        async with session_scope() as db:
            await write_flags(db, hearing.id, stats)
        return stats

    async with session_scope() as db:
        # Re-check under the write transaction: a human may have acted, or the
        # transcript changed, while the audio work ran.
        reason = await skip_reason(db, hearing.id)
        now = await _load(db, hearing.id) if reason is None else []
        if reason is None and _snapshot(now) != _snapshot(segments):
            reason = "changed_during_repair"
        if reason is not None:
            stats.update(status="skipped", reason=reason)
        else:
            cur = {int(s.idx): s for s in now}
            stats["rows_added"] = await apply_plans(db, hearing.id, cur, plans)
            await db.flush()
            for s in now:
                db.expire(s)
            await rebuild_turns_for_hearing(db, hearing.id)
            stats.update(status="applied", proposals=props[:MAX_PROPOSALS])
        stats["seconds"] = round(time.monotonic() - t0, 1)
        await write_flags(db, hearing.id, stats)
    return stats
