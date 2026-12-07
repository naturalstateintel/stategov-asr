"""Chair-recognition detector — the legislator-coverage signal.

Legislators rarely self-introduce; the CHAIR names them ('the chair recognizes
Senator Tucker', 'Senator Gilmore, you're recognized'). Measured on 15 real AR
hearings: 232 recognition events, the recognized speaker always opens the very
next segment (gap = 1). The hazard is diarization catch-all labels (one label
was the 'next label' for 7 different recognized names), so this is gated HARD:

  1. The recognized name must resolve UNIQUELY to a committee/jurisdiction
     roster legislator (this also drops regex garbage like 'makes.'/'style.').
  2. The target label (the next segment by a DIFFERENT speaker, within a small
     gap) must be the 1:1 unique target for exactly ONE recognized legislator
     across the whole hearing. A label that catches multiple names is a
     catch-all and ALL its bindings are dropped.
  3. The target label must be one we did not voice-match (a pending label).

SUGGEST-ONLY: emits a ranked candidate on the target label; never writes segment
attribution. A wrong suggestion costs the operator a glance, not a false ID.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .findings import EvidenceFinding
from .patterns import RECOGNIZE_LEAD, RECOGNIZE_TAIL, SEAT_REF
from .roster import clean_name, match_legislator

# The recognized speaker opens the next turn; allow a tiny idx gap for an
# interjected 'thank you, Mr. Chair' before they get going.
MAX_GAP = 2


def detect_chair_recognitions(
    ordered_segments: list[Any],
    target_labels: set[str],
    *,
    legislators: list[dict],
) -> list[EvidenceFinding]:
    """Suggest chair-recognized legislators for UNMATCHED target labels.

    `ordered_segments` is the hearing's full segment list ordered by idx (the
    chair's segment is often NOT on a pending label, so we scan everything).
    `target_labels` are the labels eligible to receive a suggestion (pending,
    not blocked). Returns at most one finding per target label.
    """
    # 1) Collect recognition events that resolve uniquely to a roster legislator
    #    and land on an eligible target label.
    events: list[tuple[str, str, str, int]] = []  # (target_label, leg_id, full, anchor_idx)
    n = len(ordered_segments)
    for i, s in enumerate(ordered_segments):
        text = s.text or ""
        if not text or SEAT_REF.search(text):
            continue
        names: set[str] = set()
        for rx in (RECOGNIZE_TAIL, RECOGNIZE_LEAD):
            for m in rx.finditer(text):
                names.add(m.group("name"))
        if not names:
            continue
        chair = s.diarization_label
        # The next segment spoken by a DIFFERENT label, within MAX_GAP idx.
        target = None
        for j in range(i + 1, n):
            nxt = ordered_segments[j]
            if nxt.diarization_label and nxt.diarization_label != chair:
                if nxt.idx - s.idx <= MAX_GAP:
                    target = nxt.diarization_label
                break
        if target is None or target not in target_labels:
            continue
        for raw in names:
            leg = match_legislator(clean_name(raw) or "", legislators)
            if leg is not None:
                events.append((target, leg[0], leg[1], s.idx))

    # 2) 1:1 gate — keep only target labels mapped to exactly one legislator.
    by_target: dict[str, set[str]] = defaultdict(set)
    for target, leg_id, _full, _idx in events:
        by_target[target].add(leg_id)

    findings: list[EvidenceFinding] = []
    emitted: set[str] = set()
    for target, leg_id, full, idx in events:
        if len(by_target[target]) != 1:  # catch-all -> drop every binding on it
            continue
        if target in emitted:
            continue
        emitted.add(target)
        findings.append(
            EvidenceFinding(
                signal="chair_recognition",
                label=target,
                anchor_idx=idx,
                proposed_name=full,
                resolved_legislator_id=leg_id,
                score=1.0,
                raw_span="recognized by the chair",
                reasons=[],
            )
        )
    return findings
