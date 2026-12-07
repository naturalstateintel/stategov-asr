"""merge_evidence_candidates (pure) + run_evidence_pass shadow-mode behavior."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from legtrack_media.speakers.evidence import (
    EvidenceFinding,
    merge_evidence_candidates,
    run_evidence_pass,
)


def _seg(idx, text, label="A", source_method="unknown"):
    return SimpleNamespace(idx=idx, text=text, diarization_label=label, source_method=source_method)


def test_merge_appends_after_voice_and_omits_voice_profile_id():
    voice = [{"voice_profile_id": "vp-1", "similarity": 0.71, "source": "voice_match"}]
    findings = [
        EvidenceFinding(signal="self_intro", label="A", anchor_idx=1,
                        proposed_name="Paula Stone", score=0.9, raw_span="My name is Paula Stone")
    ]
    merged = merge_evidence_candidates(voice, findings)
    assert merged[0] == voice[0]  # voice candidate untouched, stays first
    ev = merged[1]
    assert ev["source"] == "evidence" and "voice_profile_id" not in ev
    assert ev["name"] == "Paula Stone"


def test_merge_dedupes_by_identity():
    f1 = EvidenceFinding(signal="self_intro", label="A", anchor_idx=1,
                         proposed_name="Paula Stone", resolved_external_speaker_id="ext-9")
    f2 = EvidenceFinding(signal="self_intro", label="A", anchor_idx=2,
                         proposed_name="Paula Stone", resolved_external_speaker_id="ext-9")
    merged = merge_evidence_candidates([], [f1, f2])
    assert len(merged) == 1


def test_merge_is_pure_does_not_mutate_existing():
    existing = [{"voice_profile_id": "vp-1"}]
    merge_evidence_candidates(existing, [
        EvidenceFinding(signal="self_intro", label="A", anchor_idx=1, proposed_name="Jane Doe")
    ])
    assert existing == [{"voice_profile_id": "vp-1"}]


@pytest.mark.asyncio
async def test_shadow_mode_computes_but_injects_nothing():
    by_label_segments = [_seg(1, "My name is Paula Stone with DHS", label="F")]
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"),
        db=None,  # never touched in shadow
        segments=by_label_segments,
        pending_labels={"F"},
        legislators=[], witnesses=[], lexicon={},
        mode="shadow",
    )
    assert stats["mode"] == "shadow"
    assert stats["suggest"] == 1
    assert stats["injected"] == 0
    assert "Paula Stone" in stats["would_upsert_externals"]


@pytest.mark.asyncio
async def test_off_mode_short_circuits():
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=[_seg(1, "My name is Paula Stone")],
        pending_labels={"A"}, legislators=[], witnesses=[], lexicon={}, mode="off",
    )
    assert stats == {"mode": "off"}


@pytest.mark.asyncio
async def test_blocked_label_is_skipped():
    # A pending label carrying a manual segment must be left alone (fail-closed).
    segs = [_seg(1, "My name is Paula Stone with DHS", label="F", source_method="manual")]
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=segs,
        pending_labels={"F"}, legislators=[], witnesses=[], lexicon={}, mode="shadow",
    )
    assert stats["blocked_labels"] == 1
    assert stats["suggest"] == 0
