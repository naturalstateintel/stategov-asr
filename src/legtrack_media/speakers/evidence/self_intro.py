"""Self-introduction detector (the ONE active M1 signal).

A speaker naming THEMSELVES in their own opening turn ('My name is Paula Stone')
is the strongest, alignment-free identity cue, and in the real data it is almost
always a witness/agency person, exactly the cold-start external cohort voice-ID
can never seed. Pure detection + read-only resolution; no DB writes here.

NB: we do NOT use entity_correction.resolve_against_sources for the legislator
match. That matcher is a spelling CORRECTOR and returns None on an exact match
(an exact name is a no-op correction), but for identity confirmation an exact
self-intro name is precisely the signal we want. So we score the name against
the roster directly with the shared `similarity` + the same Tier-A-unique gate.
"""
from __future__ import annotations

from typing import Any

from .findings import EvidenceFinding
from .patterns import ROLL_CALL_MARKERS, SEAT_REF, find_self_intro
from .roster import match_legislator as _match_legislator


def detect_self_intros(
    by_label: dict[str, list[Any]],
    *,
    legislators: list[dict],
    witnesses: list[dict],
    lexicon: dict[str, Any],
) -> list[EvidenceFinding]:
    """One finding per label whose opening turn carries a trusted self-intro.

    `by_label` maps a diarization label to its TranscriptSegment rows (objects
    exposing .idx and .text). Only the first trusted self-intro per label is
    emitted (the speaker introduces themselves once). `witnesses`/`lexicon` are
    accepted for forward-compat (M2 external dedup) but unused in M1 detection.
    """
    findings: list[EvidenceFinding] = []
    for label, segs in by_label.items():
        for s in sorted(segs, key=lambda x: x.idx):
            text = s.text or ""
            hit = find_self_intro(text)
            if hit is None:
                continue
            name, _pos = hit
            reasons: list[str] = []
            if SEAT_REF.search(text):
                reasons.append("seat_reference")
            if ROLL_CALL_MARKERS.search(text):
                reasons.append("roll_call_context")

            leg = _match_legislator(name, legislators)
            if leg is not None:
                leg_id, full, score, runner = leg
                findings.append(
                    EvidenceFinding(
                        signal="self_intro", label=label, anchor_idx=s.idx,
                        proposed_name=full, resolved_legislator_id=leg_id,
                        score=round(score, 3), runner_up=round(runner, 3),
                        raw_span=text[:120], reasons=reasons,
                    )
                )
            else:
                # No unique roster match -> propose the spoken name as a new
                # external speaker (the common witness/agency case).
                findings.append(
                    EvidenceFinding(
                        signal="self_intro", label=label, anchor_idx=s.idx,
                        proposed_name=name, resolved_legislator_id=None,
                        score=1.0, runner_up=0.0,
                        raw_span=text[:120], reasons=reasons,
                    )
                )
            break  # first trusted self-intro per label only
    return findings
