"""Text-evidence speaker-attribution layer.

SUGGEST-ONLY and shadow-first. Two active signals, each covering a cohort
voice-ID struggles with:
  - self-introduction ('My name is <Full Name>') -> witnesses / externals;
  - chair-recognition ('the chair recognizes Senator Tucker') -> legislators,
    gated to a unique roster match landing on a 1:1 (non-catch-all) label.
Both surface as ranked review-queue candidates on an unmatched label; the
operator confirms, which mints + enrolls a real voiceprint. Roll-call is a
non-surfacing stub. NOTHING is auto-written to transcript_segments (no
source_method='evidence'); the trust cascade cannot be violated because the
pass never touches segment attribution.

Modes (settings.evidence_pass_mode): off | shadow | live. See config.py.
"""
from __future__ import annotations

from typing import Any

from .chair_recognition import detect_chair_recognitions
from .findings import EvidenceFinding, decide_disposition
from .injection import (
    _BLOCKING_SOURCE_METHODS,
    _upsert_external_speaker,
    apply_attributions,
    inject_into_pending_queue,
    merge_evidence_candidates,
)
from .roll_call import detect_roll_call
from .self_intro import detect_self_intros

__all__ = [
    "run_evidence_pass",
    "EvidenceFinding",
    "decide_disposition",
    "merge_evidence_candidates",
    "detect_self_intros",
]


def _count_reasons(findings: list[EvidenceFinding]) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in findings:
        for r in f.reasons or ["unspecified"]:
            out[r] = out.get(r, 0) + 1
    return out


async def run_evidence_pass(
    hearing: Any,
    db: Any,
    *,
    segments: list[Any],
    pending_labels: set[str],
    legislators: list[dict],
    witnesses: list[dict],
    lexicon: dict[str, Any],
    mode: str = "shadow",
    attribute_mode: str = "off",
    voice_top_by_label: dict[str, dict] | None = None,
    unverified_confidence: float = 0.79,
) -> dict:
    """Compute evidence findings for the hearing's UNMATCHED labels, optionally
    AUTO-ATTRIBUTE the high-confidence chair-recognition ones (attribute_mode),
    and inject the rest as SUGGEST candidates (mode). Returns telemetry. Never
    commits. Caller wraps in try/except so a failure degrades to voice-only.
    """
    if mode == "off" and attribute_mode == "off":
        return {"mode": "off"}

    by_label: dict[str, list[Any]] = {}
    blocked: set[str] = set()
    for s in segments:
        lbl = s.diarization_label
        if not lbl or lbl not in pending_labels:
            continue
        if (s.source_method or "") in _BLOCKING_SOURCE_METHODS:
            blocked.add(lbl)
        by_label.setdefault(lbl, []).append(s)
    for b in blocked:
        by_label.pop(b, None)  # fail-closed: never touch a manually/voice-claimed label

    # Eligible targets = pending labels we did not block.
    eligible = set(by_label.keys())
    # Chair-recognition scans the WHOLE ordered transcript (the chair's segment
    # is usually not on a pending label) but only suggests onto eligible labels.
    ordered = sorted(
        (s for s in segments if s.diarization_label), key=lambda s: s.idx
    )

    findings: list[EvidenceFinding] = []
    findings += detect_self_intros(
        by_label, legislators=legislators, witnesses=witnesses, lexicon=lexicon
    )
    findings += detect_chair_recognitions(ordered, eligible, legislators=legislators)
    findings += detect_roll_call(by_label)  # [] in M1
    for f in findings:
        f.disposition = decide_disposition(f)

    # --- Auto-attribution (chair-recognition only, gated upstream) ------------
    # Eligible = a chair-recognition finding resolved to a roster legislator.
    # Tier 'agreement' when the label's top voiceprint candidate concurs, else
    # 'unverified' (chair alone). Self-intro never auto-attributes.
    vtop = voice_top_by_label or {}
    attribute_eligible = [
        f for f in findings
        if f.signal == "chair_recognition" and f.resolved_legislator_id and f.disposition == "suggest"
    ]
    for f in attribute_eligible:
        vt = vtop.get(f.label) or {}
        agrees = bool(vt.get("legislator_id")) and str(vt["legislator_id"]) == str(f.resolved_legislator_id)
        f.tier = "agreement" if agrees else "unverified"
        if agrees and vt.get("similarity") is not None:
            f.score = float(vt["similarity"])

    attributed = 0
    attributed_labels: set[str] = set()
    if attribute_mode == "live" and attribute_eligible:
        attributed = await apply_attributions(
            db, hearing.id, attribute_eligible, unverified_confidence=unverified_confidence
        )
        # Exclude attempted-attribute labels from the suggestion set either way
        # (do not both auto-name and suggest the same label).
        attributed_labels = {f.label for f in attribute_eligible}

    suggest = [f for f in findings if f.disposition == "suggest" and f.label not in attributed_labels]
    skipped = [f for f in findings if f.disposition == "skip"]

    stats: dict[str, Any] = {
        "mode": mode,
        "pending_labels": len(pending_labels),
        "blocked_labels": len(blocked),
        "self_intro_found": sum(1 for f in findings if f.signal == "self_intro"),
        "chair_recognition_found": sum(
            1 for f in findings if f.signal == "chair_recognition"
        ),
        "suggest": len(suggest),
        "suggest_self_intro": sum(
            1 for f in suggest if f.signal == "self_intro"
        ),
        "suggest_chair_recognition": sum(
            1 for f in suggest if f.signal == "chair_recognition"
        ),
        "skipped": len(skipped),
        "skipped_reasons": _count_reasons(skipped),
        "suggest_legislators": sorted(
            {f.proposed_name for f in suggest if f.resolved_legislator_id}
        ),
        "would_upsert_externals": sorted(
            {f.proposed_name for f in suggest if not f.resolved_legislator_id}
        ),
        # Target labels that would receive a suggestion — lets a retroactive
        # backfill count which pending labels get rescued.
        "suggest_labels": sorted({f.label for f in suggest}),
        "injected": 0,
        # Auto-attribution telemetry (the chair-recognition write path).
        "attribute_mode": attribute_mode,
        "would_attribute": len(attribute_eligible),
        "would_attribute_unverified": sum(1 for f in attribute_eligible if f.tier == "unverified"),
        "would_attribute_agreement": sum(1 for f in attribute_eligible if f.tier == "agreement"),
        "attributed": attributed,
        "attributed_legislators": sorted({f.proposed_name for f in attribute_eligible}),
    }

    if mode == "live":
        for f in suggest:
            if not f.resolved_legislator_id and not f.resolved_external_speaker_id:
                f.resolved_external_speaker_id = str(
                    await _upsert_external_speaker(db, f.proposed_name)
                )
        stats["injected"] = await inject_into_pending_queue(db, hearing.id, suggest)

    return stats
