"""EvidenceFinding + the single disposition chokepoint for the text layer.

Dispositions are 'suggest' | 'skip' ONLY. There is intentionally no 'attribute'
(no segment write) yet, deferred to a later phase behind text+voice agreement.
Active signals: self_intro (witnesses/externals) + chair_recognition
(legislators). See docs/m1-text-evidence-spec.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Disposition = Literal["suggest", "skip"]


@dataclass
class EvidenceFinding:
    signal: str                                   # 'self_intro' (M1) ; chair/roll are stubs
    label: str                                    # diarization label this names
    anchor_idx: int                               # segment idx the evidence was found in
    proposed_name: str                            # cleaned display name
    resolved_legislator_id: str | None = None     # set when it matched the roster
    resolved_external_speaker_id: str | None = None  # set only when live-applied
    score: float = 0.0
    runner_up: float = 0.0
    raw_span: str = ""
    disposition: Disposition = "skip"
    # Auto-attribution tier when this finding is written (no human click):
    # 'unverified' (chair alone) or 'agreement' (a voiceprint concurs). None
    # when the finding is only suggested, not attributed.
    tier: str | None = None
    reasons: list[str] = field(default_factory=list)


def decide_disposition(f: EvidenceFinding) -> Disposition:
    """The one policy gate. Never returns 'attribute' (no segment write yet)."""
    if "seat_reference" in f.reasons or "roll_call_context" in f.reasons:
        return "skip"

    # Chair-recognition: the detector already applied the unique-roster +
    # 1:1-label gates, so a finding with a resolved legislator is a suggest.
    if f.signal == "chair_recognition":
        return "suggest" if f.resolved_legislator_id else "skip"

    if f.signal != "self_intro":
        return "skip"  # roll-call is non-surfacing
    if f.resolved_legislator_id:
        return "suggest"
    # Self-intro external path: only a real multi-token personal name suggests.
    from .patterns import is_personal_name

    if f.proposed_name and is_personal_name(f.proposed_name):
        return "suggest"
    f.reasons.append("name_not_resolvable")
    return "skip"
