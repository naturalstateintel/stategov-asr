"""Unit tests for cloud-only desk nameplate OCR integration in speaker-ID v2."""
from __future__ import annotations

import itertools
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from legtrack_media.speakers.v2.chair import ChairParams, chair_step
from legtrack_media.speakers.v2.fusion import unit
from legtrack_media.speakers.v2.run import run_speaker_v2
from legtrack_media.speakers.v2.visual_ocr import (
    resolve_visual_signals,
    select_ocr_timestamps,
)


def _turn(idx: int, start_ms: int, end_ms: int, text: str, label: str = "A"):
    return SimpleNamespace(
        idx=idx,
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
        diarization_label=label,
        source_method="unknown",
        evidence=None,
    )


def _roster():
    return [
        {"id": "00000000-0000-0000-0000-000000000001", "full_name": "Mary Bentley", "chamber": "H", "committee": True, "role": "co_chair"},
        {"id": "00000000-0000-0000-0000-000000000002", "full_name": "Missy Irvin", "chamber": "S", "committee": True, "role": "co_chair"},
        {"id": "00000000-0000-0000-0000-000000000003", "full_name": "Rick Beck", "chamber": "H", "committee": True, "role": "member"},
        {"id": "00000000-0000-0000-0000-000000000004", "full_name": "Jane English", "chamber": "S", "committee": True, "role": "member"},
        {"id": "00000000-0000-0000-0000-000000000005", "full_name": "Joshua Bryant", "chamber": "S", "committee": True, "role": "member"},
        {"id": "00000000-0000-0000-0000-000000000006", "full_name": "Fred Love", "chamber": "S", "committee": False, "role": None},
    ]


def test_select_ocr_timestamps_prioritizes_chair_and_distinct_labels():
    turns = [
        _turn(0, 10_000, 20_000, "We will call this meeting to order.", "A"),
        _turn(1, 25_000, 45_000, "Thank you Madam Chair, here is our report.", "B"),
        _turn(2, 50_000, 70_000, "I have a question about Medicaid funding.", "C"),
        _turn(3, 80_000, 95_000, "Any other questions? Seeing none.", "A"),
    ]
    ts = select_ocr_timestamps(turns, max_frames=4)
    assert len(ts) == 4
    assert ts == sorted(ts)
    assert all(abs(b - a) >= 4.0 for a, b in itertools.pairwise(ts))


def test_resolve_visual_signals_tight_desk_vs_wide_dais_and_staff():
    turns = [
        _turn(0, 260_000, 290_000, "Call the meeting to order.", "A"),
        _turn(10, 1_415_000, 1_445_000, "Thank you Madam Chair, my question is...", "E"),
        _turn(15, 1_830_000, 1_860_000, "We work with workforce agencies.", "D"),
    ]
    records = [
        # Wide dais shot: 5 names -> room_present + staff_names, NO single-turn assignment
        {
            "frame_ts": 271.7,
            "shot_type": "desk_member",
            "chyron_text": "95th General Assembly ALC Subcommittee",
            "nameplate_text": "Rep. Bentley Sen. English Caitlyn Steele Sen. Bryant",
            "slide_title": None,
            "readable_person_names": ["Rep. Bentley", "Sen. English", "Caitlyn Steele", "Sen. Bryant"],
        },
        # Tight single-desk shot: Rep. Beck -> turn 10 video signal + desk_nameplate receipt
        {
            "frame_ts": 1425.5,
            "shot_type": "desk_member",
            "chyron_text": "95th General Assembly ALC Subcommittee",
            "nameplate_text": "Rep. Beck House",
            "slide_title": None,
            "readable_person_names": ["Rep. Beck"],
        },
        # Podium shot: no nameplate -> ignored cleanly
        {
            "frame_ts": 1836.4,
            "shot_type": "podium_speaker",
            "chyron_text": "95th General Assembly ALC Subcommittee",
            "nameplate_text": None,
            "slide_title": None,
            "readable_person_names": [],
        },
    ]

    res = resolve_visual_signals(records, turns, _roster())
    assert 0 not in res.turn_signals
    assert 15 not in res.turn_signals
    assert 10 in res.turn_signals
    assert res.turn_signals[10].key == "leg:00000000-0000-0000-0000-000000000003"
    assert res.turn_receipts[10]["cue_kind"] == "desk_nameplate"
    assert res.turn_receipts[10]["frame_ts"] == 1425.5
    assert "leg:00000000-0000-0000-0000-000000000001" in res.room_present
    assert "leg:00000000-0000-0000-0000-000000000004" in res.room_present
    assert "Caitlyn Steele" in res.staff_names
    assert not res.conflicts


def test_resolve_visual_signals_marks_conflict_when_two_frames_disagree():
    turns = [_turn(10, 100_000, 140_000, "Long turn.", "E")]
    records = [
        {"frame_ts": 110.0, "shot_type": "desk_member", "nameplate_text": "Rep. Beck", "readable_person_names": ["Rep. Beck"]},
        {"frame_ts": 125.0, "shot_type": "desk_member", "nameplate_text": "Sen. Love", "readable_person_names": ["Sen. Love"]},
    ]
    res = resolve_visual_signals(records, turns, _roster())
    assert 10 not in res.turn_signals
    assert 10 in res.conflicts


def test_chair_step_visual_room_present_disambiguates_co_chairs():
    v_chair = unit(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v_other = unit(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    tv = {0: v_chair, 2: v_chair, 4: v_chair, 1: v_other}
    cue_texts = {
        0: "We will call this meeting to order.",
        1: "Thank you Madam Chair.",
        2: "Any other questions? Seeing none.",
        4: "We stand adjourned.",
    }
    texts = [cue_texts[i] for i in sorted(cue_texts)]
    ent = {"leg:00000000-0000-0000-0000-000000000003": v_other, "leg:00000000-0000-0000-0000-000000000004": unit(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))}

    # Without room_present: 2 co-chairs and no voice match -> refuses (no_source)
    out_none, dbg_none = chair_step(tv, texts, cue_texts, {}, ent, _roster(), ChairParams(role=True))
    assert out_none == {}
    assert dbg_none["refused"] == "no_source"

    # With room_present showing ONLY Rep. Bentley at the dais -> visual + role agree!
    out_vis, dbg_vis = chair_step(
        tv,
        texts,
        cue_texts,
        {},
        ent,
        _roster(),
        ChairParams(role=True),
        room_present={"leg:00000000-0000-0000-0000-000000000001", "leg:00000000-0000-0000-0000-000000000004"},
    )
    assert out_vis == {0: "leg:00000000-0000-0000-0000-000000000001", 2: "leg:00000000-0000-0000-0000-000000000001", 4: "leg:00000000-0000-0000-0000-000000000001"}
    assert dbg_vis["votes"] == {"visual": "leg:00000000-0000-0000-0000-000000000001", "role": "leg:00000000-0000-0000-0000-000000000001"}


@pytest.mark.asyncio
async def test_run_speaker_v2_corroborates_desk_nameplate_plus_voice(monkeypatch):
    from legtrack_media.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "speaker_v2_visual_ocr_mode", "live")
    monkeypatch.setattr(settings, "speaker_v2_auto_verify_mode", "live")
    monkeypatch.setattr(settings, "speaker_v2_mixed_guard", True)
    monkeypatch.setattr(settings, "speaker_v2_chair", False)
    monkeypatch.setattr(settings, "openrouter_speakers_api_key", "")
    monkeypatch.setattr(settings, "openrouter_api_key", "")

    v_beck = unit(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v_eng = unit(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    turns = [
        _turn(10, 100_000, 120_000, "I have a question on the Medicaid waiver.", "E"),
        _turn(11, 125_000, 145_000, "Thank you for the update.", "F"),
    ]
    hearing = SimpleNamespace(
        id=uuid.uuid4(),
        title="ALC - Hospital",
        date="2026-12-14",
        jurisdiction="AR",
        audio_url="https://example.test/a.mp3",
        video_url="https://example.test/v.mp4",
    )

    def fake_embed(_url, _turns, return_windows=False):
        tv = {10: v_beck, 11: v_eng}
        if return_windows:
            return tv, {10: np.stack([v_beck, v_beck]), 11: np.stack([v_eng, v_eng])}
        return tv

    async def fake_ocr(_hearing, _turns, _legs, _known, _settings):
        res = resolve_visual_signals(
            [{"frame_ts": 108.0, "shot_type": "desk_member", "nameplate_text": "Rep. Beck House", "readable_person_names": ["Rep. Beck"]}],
            turns,
            _roster(),
        )
        res.stats = {"mode": "live", "single_desk_signals": 1}
        return res

    # Inject a fake LibraryStore with origins populated so corroborate() runs cleanly on dry_run.
    from legtrack_media.speakers.v2 import run as run_mod

    class FakeStore:
        def __init__(self, _db):
            self.origins = {
                "leg:00000000-0000-0000-0000-000000000003": 3,
                "leg:00000000-0000-0000-0000-000000000004": 3,
            }

        async def entries(self, _hid):
            return (
                {
                    "leg:00000000-0000-0000-0000-000000000003": v_beck,
                    "leg:00000000-0000-0000-0000-000000000004": v_eng,
                },
                {
                    "leg:00000000-0000-0000-0000-000000000003": ("Rick Beck", "00000000-0000-0000-0000-000000000003"),
                    "leg:00000000-0000-0000-0000-000000000004": ("Jane English", "00000000-0000-0000-0000-000000000004"),
                },
            )

    monkeypatch.setattr(run_mod, "LibraryStore", FakeStore)
    turns_out: list[dict] = []
    stats = await run_speaker_v2(
        hearing,
        None,  # type: ignore[arg-type]
        turns,
        _roster(),
        [],
        "live",
        embed=fake_embed,
        dry_run=True,
        turns_out=turns_out,
        known=[],
        visual_ocr=fake_ocr,
    )
    assert stats["visual_ocr"]["single_desk_signals"] == 1
    assert stats["auto_verify"]["count"] == 1
    row_10 = next(r for r in turns_out if r["segment_idx"] == 10)
    assert row_10["verification"]["cue_kind"] == "desk_nameplate"
    assert row_10["verification"]["frame_ts"] == 108.0
    assert row_10["verification"]["rule"] == "voice+cue"
