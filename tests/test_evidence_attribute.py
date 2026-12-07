"""Auto-attribution tiers (shadow): chair-recognition computes would-attribute
+ tier (unverified alone, agreement when a voiceprint concurs). Shadow writes
nothing (db is never touched)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from legtrack_media.speakers.evidence import run_evidence_pass

ROSTER = [
    {"id": "u-tucker", "full_name": "Clarke Tucker"},
    {"id": "u-flowers", "full_name": "Vivian Flowers"},
]


def _seg(idx, text, label, source_method="unknown"):
    return SimpleNamespace(idx=idx, text=text, diarization_label=label, source_method=source_method)


def _segs():
    return [
        _seg(1, "Senator Tucker, you're recognized", "C"),
        _seg(2, "Thank you, Mr. Chair, on the bill I move do pass", "A"),
    ]


@pytest.mark.asyncio
async def test_shadow_would_attribute_chair_as_unverified():
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=_segs(),
        pending_labels={"A"}, legislators=ROSTER, witnesses=[], lexicon={},
        mode="off", attribute_mode="shadow",
    )
    assert stats["would_attribute"] == 1
    assert stats["would_attribute_unverified"] == 1
    assert stats["would_attribute_agreement"] == 0
    assert stats["attributed"] == 0  # shadow never writes
    assert "Clarke Tucker" in stats["attributed_legislators"]


@pytest.mark.asyncio
async def test_shadow_promotes_to_agreement_when_voice_top_concurs():
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=_segs(),
        pending_labels={"A"}, legislators=ROSTER, witnesses=[], lexicon={},
        mode="off", attribute_mode="shadow",
        voice_top_by_label={"A": {"legislator_id": "u-tucker", "similarity": 0.71}},
    )
    assert stats["would_attribute_agreement"] == 1
    assert stats["would_attribute_unverified"] == 0
    assert stats["attributed"] == 0


@pytest.mark.asyncio
async def test_disagreeing_voice_top_stays_unverified():
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=_segs(),
        pending_labels={"A"}, legislators=ROSTER, witnesses=[], lexicon={},
        mode="off", attribute_mode="shadow",
        voice_top_by_label={"A": {"legislator_id": "u-flowers", "similarity": 0.71}},
    )
    assert stats["would_attribute_unverified"] == 1
    assert stats["would_attribute_agreement"] == 0


@pytest.mark.asyncio
async def test_off_off_short_circuits():
    stats = await run_evidence_pass(
        hearing=SimpleNamespace(id="h1"), db=None, segments=_segs(),
        pending_labels={"A"}, legislators=ROSTER, witnesses=[], lexicon={},
        mode="off", attribute_mode="off",
    )
    assert stats == {"mode": "off"}
