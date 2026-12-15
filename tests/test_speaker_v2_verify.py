from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest

from legtrack_media.speakers.v2 import live, run
from legtrack_media.speakers.v2.fusion import FusionResult
from legtrack_media.speakers.v2.library import LibraryStore, entries_from
from legtrack_media.speakers.v2.short import inherit_short
from legtrack_media.speakers.v2.signals import regex_signals
from legtrack_media.speakers.v2.verify import corroborate

A, B = np.eye(3)[:2]
KEY = "ext:cameron christie"
ENT = {KEY: A, "other": B}
ORIGINS = {KEY: ["other-hearing"]}
CUE = {"key": KEY, "cue_seg_idx": 0, "cue_kind": "self_intro", "cue_quote": "I'm Cameron Christie."}


def voice(x, y=0):
    return np.array([x, y, np.sqrt(1 - x*x - y*y)])


def check(tv, *, wins=None, cues=None, excluded=None, conflicts=None, cluster=False):
    res = FusionResult({0: KEY}, {0: "anchor"})
    if cluster:
        res.clusters = [list(tv)]
    return corroborate(tv, wins or {}, res, ENT, ORIGINS, cues or {0: [CUE]},
                       excluded or set(), conflicts or set())


def test_voice_thresholds_and_anchor_propagation():
    receipt = check({0: voice(.72), 1: voice(.75), 2: voice(.749), 3: voice(.75, .61)})
    assert set(receipt) == {0, 1}
    assert receipt[1]["corroborated_anchor_idx"] == 0
    assert receipt[1]["voice_lib_hearings"] == ["other-hearing"]
    assert receipt[1]["cue_quote"] == CUE["cue_quote"]
    assert not check({0: voice(.719)})
    assert not check({0: voice(.72, .58)})
    assert not check({0: A}, wins={0: [B, B, A]})
    assert not check({0: A}, cues={0: [CUE, dict(CUE, key="other")]})
    assert not check({0: A}, excluded={0})
    assert not check({0: A}, conflicts={0})


def test_cluster_requires_purity_and_individual_voice():
    assert check({0: voice(.65), 1: A}, cluster=True)[0]["rule"] == "cluster+cue"
    assert not check({0: voice(.649), 1: A}, cluster=True)
    assert not check({0: voice(.65), 1: A}, cluster=True, cues={0: [CUE], 1: [dict(CUE, key="other")]})


def test_quality_and_twin_exclusion_preserve_actual_sources():
    per = {KEY: {"self": A, "twin": A, "one": A, "two": A}}
    single = {(KEY, "one"), (KEY, "two")}
    assert not entries_from(per, {"self", "twin", "two"}, single=single)
    origins = {}
    assert KEY in entries_from(per, {"self", "twin"}, single=single, origins=origins)
    assert origins == {KEY: ["one", "two"]}


def turn(i, text, label="A", duration=5000):
    return SimpleNamespace(idx=i, text=text, diarization_label=label, start_ms=i*5000,
                           end_ms=i*5000+duration, source_method="unknown", evidence=None)


def test_directional_cues_and_gap():
    legs = [{"id": "1", "full_name": "Mary Beck"}, {"id": "2", "full_name": "Ann Garner"}]
    for text, target in (("Representative Beck.", 2), ("Thank you, Representative Beck.", 0),
                         ("Rep. Garner, I love this question.", 0)):
        cues = {}
        turns = [turn(0, "How much?"), turn(1, text), turn(2, "Next.")]
        regex_signals(turns, legs, [], [], cues=cues)
        assert set(cues) == {target}
        assert cues[target][0]["cue_seg_idx"] == 1
        turns[0].end_ms -= 4001
        turns[2].start_ms += 4001
        assert not regex_signals(turns, legs, [], [])[0]
    cues = {}
    assert not regex_signals([turn(0, "Christie with WorkEd Consulting.")], [], [],
                             ["Cameron Christie"], cues=cues)[0]
    assert cues[0][0]["key"] == KEY


@pytest.mark.parametrize("label", ["", None, "Unidentified speaker", "A"])
def test_short_turn_inheritance_is_nonrecursive_and_requires_voice(label):
    turns = [turn(0, "Speech", label, 10000), turn(1, "Yes.", label, 900),
             turn(2, "No.", label, 2100), turn(3, "Thanks.", label, 2999)]
    base = dict(segment_idx=0, identity_key=KEY, tier="auto", method="anchor")
    rows = [base]
    inherit_short(turns, rows, {0: A, 2: B, 3: A}, ENT, set(), set(), {})
    assert [r["segment_idx"] for r in rows] == ([0, 1, 3] if label == "A" else [0])
    assert all(r["method"] == "short-inherit" and r["tier"] == "auto" for r in rows[1:])
    rows = [base]
    inherit_short(turns, rows, {0: A}, ENT, set(), {2}, {})
    assert rows == [base]


@pytest.mark.parametrize("mode", ["off", "shadow", "live"])
async def test_modes_and_locked_segments(monkeypatch, mode):
    settings = SimpleNamespace(speaker_v2_mixed_guard=True, openrouter_api_key="",
                               speaker_v2_auto_verify_mode=mode)
    monkeypatch.setattr(run, "get_settings", lambda: settings)
    async def entries(self, _hid):
        self.origins = ORIGINS
        return ENT, {KEY: ("Cameron Christie", None)}
    monkeypatch.setattr(LibraryStore, "entries", entries)
    monkeypatch.setattr(LibraryStore, "replace_turns", AsyncMock())
    monkeypatch.setattr(LibraryStore, "replace_hearing_anchors", AsyncMock())
    monkeypatch.setattr(live, "apply_live", AsyncMock(return_value={}))
    turns = [turn(i, "I'm Cameron Christie. I'm here with WorkEd Consulting.") for i in range(4)]
    turns[1].source_method = "manual"
    turns[2].evidence = {"segment_repair": {}}
    turns[3].evidence = {"kind": "swipe_reject"}
    def embed(_url, segs, **kw):
        assert [s.idx for s in segs] == [0]
        return {0: A}, {}
    stats = await run.run_speaker_v2(SimpleNamespace(id=uuid4(), audio_url="unused"), AsyncMock(),
                                     turns, [], [], "live", embed=embed, known=[])
    assert stats["auto_verify"]["count"] == int(mode != "off")
    assert len(stats["self_intros"]) == 1
    assert stats["self_intros"][0]["stated_org"] == "WorkEd Consulting"
    row, = live.apply_live.await_args.args[2]
    assert ("verification" in row) == (mode == "live")


async def test_revert_scopes_both_methods():
    from sqlalchemy.dialects.postgresql import dialect
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(rowcount=1)
    assert await live.revert_live(db, uuid4()) == 2
    for call in db.execute.await_args_list:
        sql = str(call.args[0].compile(dialect=dialect(), compile_kwargs={"literal_binds": True}))
        assert "source_method IN ('speaker_v2', 'verified_auto')" in sql
        assert "hearing_id =" in sql


async def test_live_evidence_for_verified_inherited_and_unvetted(monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import MagicMock

    from sqlalchemy.dialects.postgresql import dialect

    segments = [turn(i, "Test.") for i in range(3)]
    for s in segments:
        s.confidence = None
    result = MagicMock(rowcount=1)
    result.scalars.return_value = []
    result.all.return_value = segments
    db = AsyncMock()
    db.execute.return_value = result
    monkeypatch.setattr(live, "revert_live", AsyncMock(return_value=0))
    monkeypatch.setattr(live, "rebuild_turns_for_hearing", AsyncMock(return_value=1))
    lid = uuid4()
    row = dict(segment_idx=0, method="anchor", tier="auto", identity_key=f"leg:{lid}",
               legislator_id=lid, display_name="Ann Lee", verification={"rule": "voice+cue"},
               run_at=datetime.now(UTC))
    await live.apply_live(db, uuid4(), [row, dict(row, segment_idx=1, method="short-inherit")],
                          intros={2: {"stated_name": "Cameron Christie"}})
    writes = [call.args[0].compile(dialect=dialect()).params for call in db.execute.await_args_list
              if str(call.args[0]).startswith("UPDATE transcript_segments")]
    assert writes[0]["source_method"] == "verified_auto"
    assert writes[0]["evidence"]["verification"] == row["verification"]
    assert writes[1]["source_method"] == "speaker_v2" and "verification" not in writes[1]["evidence"]
    assert "source_method" not in writes[2]
    assert writes[2]["evidence"]["self_identified"]["stated_name"] == "Cameron Christie"


@pytest.mark.parametrize("source", ["archive", "human", "research", "anchor"])
async def test_single_row_source_quality(source):
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(all=lambda: [
        (KEY, "previous", None, A, "Cameron Christie", None, 1, source)])
    store = LibraryStore(db)
    store.twins = AsyncMock(return_value={"current", "twin"})
    entries, _ = await store.entries("current")
    store.twins.assert_awaited_once_with("current")
    assert (KEY in entries) == (source != "anchor")
