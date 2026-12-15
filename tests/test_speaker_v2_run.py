"""Speaker-ID v2 orchestration in shadow mode: embed + LLM mocked.

The no-DB test records every statement run_speaker_v2 issues and proves it only
ever touches its own tables (plus the hearings telemetry flag). The DB test runs
the same scenario against a real schema (MEDIA_TEST_DATABASE_URL) and checks
transcript_segments, the review queue and voice_profiles are unchanged.
"""
from __future__ import annotations

import json
import os
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from legtrack_media.speakers.v2 import run as v2run

TUCKER = "11111111-1111-1111-1111-111111111111"
ROSTER = [
    {"id": TUCKER, "full_name": "Jane Tucker", "chamber": "senate", "committee": True},
    {"id": "22222222-2222-2222-2222-222222222222", "full_name": "Bob Gilmore", "chamber": "house"},
]
WITNESSES = [{"name": "Paula Stone", "title": "Director", "org": "Department of Health"}]

RNG = np.random.default_rng(3)
VOICE = {k: RNG.standard_normal(192) for k in ("chair", "tucker", "paula")}


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


# idx, label, voice, dur_ms, text, source_method
SCRIPT = [
    (0, "A", "chair", 5000, "Thank you. Senator Tucker, you're recognized.", "unknown"),
    (1, "B", "tucker", 10000, "Thank you Mister Chair, a question on the fiscal impact.", "unknown"),
    (2, "C", "paula", 9000, "Good morning. My name is Paula Stone with the Department of Health.", "unknown"),
    (3, "C", "paula", 12000, "The program serves about forty counties today.", "unknown"),
    (4, "C", "paula", 8000, "Again, this is Paula Stone for the record.", "unknown"),
    (5, "C", "paula", 9000, "Human-confirmed turn.", "manual"),
    (6, "C", "paula", 1000, "Yes.", "unknown"),
    (7, "B", "tucker", 10000, "Follow-up: how many staff does that take?", "unknown"),
    (8, "C", "paula", 10000, "About twelve full-time positions.", "unknown"),
]


def segments():
    out, t = [], 0
    for idx, label, _v, dur, text, sm in SCRIPT:
        out.append(SimpleNamespace(idx=idx, start_ms=t, end_ms=t + dur, text=text,
                                   diarization_label=label, source_method=sm))
        t += dur + 500
    return out


def fake_embed(seen):
    def embed(_url, segs):
        seen.extend(int(s.idx) for s in segs)
        voice = {i: v for i, _l, v, *_ in SCRIPT}
        return {int(s.idx): _unit(VOICE[voice[int(s.idx)]] + 0.3 * RNG.standard_normal(192) / 14)
                for s in segs if s.end_ms - s.start_ms >= 1500}
    return embed


PAULA_CLAIMS = [
    {"turn": 4, "name": "Paula Stone", "role": "witness", "cue_turn": 4,
     "cue": "this is Paula Stone for the record"},
    {"turn": 3, "name": "Bob Gilmore", "role": "legislator", "cue_turn": 3,
     "cue": "invented words not in the transcript"},
]
TUCKER_CLAIM = {"turn": 1, "name": "Jane Tucker", "role": "legislator", "cue_turn": 0,
                "cue": "Senator Tucker, you're recognized"}
USAGE = {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940}


async def fake_complete(_prompt):
    return {"turns": [*PAULA_CLAIMS, TUCKER_CLAIM]}, USAGE


async def complete_without_tucker(_prompt):
    return {"turns": PAULA_CLAIMS}, USAGE


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(v2run, "get_settings", lambda: SimpleNamespace(
        openrouter_api_key="", speaker_v2_llm_model="test-model"))


class _Result:
    def scalars(self):
        return iter([])

    def all(self):
        return []


class RecordingDB:
    def __init__(self):
        self.sql: list[str] = []
        self.params: list = []

    async def execute(self, stmt, params=None):
        self.sql.append(str(stmt))
        self.params.append(params)
        return _Result()


def _check(stats):
    assert stats["mode"] == "shadow"
    assert stats["human_locked"] == 1
    assert stats["anchors"] == 2  # regex intro (2) + LLM intro (4)
    assert stats["llm"]["accepted"] == 2 and stats["llm"]["dropped"] == {"cue_not_found": 1}
    assert stats["llm"]["usage"]["total_tokens"] == 940


async def test_shadow_writes_only_its_own_tables():
    db = RecordingDB()
    seen: list[int] = []
    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url="https://example.invalid/a.mp3",
                              title="Senate Health", date="2026-01-01")
    stats = await v2run.run_speaker_v2(hearing, db, segments(), ROSTER, WITNESSES, "shadow",
                                       embed=fake_embed(seen), complete=fake_complete)
    _check(stats)
    assert 5 not in seen  # a human verdict is not even embedded
    for s in db.sql:
        low = s.lower()
        for forbidden in ("transcript_segments", "speaker_review_queue", "voice_profiles"):
            assert forbidden not in low, s
    writes = [s for s in db.sql if not s.lstrip().upper().startswith("SELECT")]
    assert all(("speaker_v2_turns" in s or "voice_library_v2" in s or s.startswith("UPDATE hearings"))
               for s in writes), writes
    turns = next(p for s, p in zip(db.sql, db.params, strict=True) if s.startswith("INSERT INTO speaker_v2_turns"))
    named = {r["segment_idx"]: (r["display_name"], r["method"]) for r in turns}
    assert named[1] == ("Jane Tucker", "weak-text")
    assert named[2][1] == named[4][1] == "anchor"
    assert named[3] == ("Paula Stone", "cluster") and named[8] == ("Paula Stone", "cluster")
    assert named[7] == ("Jane Tucker", "cluster")
    assert 0 not in named and 5 not in named and 6 not in named
    lib = next(p for s, p in zip(db.sql, db.params, strict=True) if s.startswith("INSERT INTO voice_library_v2"))
    # Jane Tucker's one anchor turn is written too, flagged n_turns=1 (gated at lookup)
    assert sorted((r["identity_key"], r["n_turns"]) for r in lib) == [
        ("ext:paula stone", 2), ("leg:11111111-1111-1111-1111-111111111111", 1)]
    flags = next(p for s, p in zip(db.sql, db.params, strict=True) if s.startswith("UPDATE hearings"))
    st = json.loads(flags["flags"])["speaker_v2"]
    assert st["named_total_turns"] == len(named)
    assert 0 < st["auto_minutes"] <= st["named_total_minutes"]


async def test_regex_cue_the_reader_did_not_back_needs_voice():
    # The reader ran and made no claim for turn 1; the regex recognition alone has
    # no voice support (Tucker has no anchor and no library entry), so no name.
    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url="x", title="t", date=None)
    stats = await v2run.run_speaker_v2(hearing, RecordingDB(), segments(), ROSTER, WITNESSES, "shadow",
                                       embed=fake_embed([]), complete=complete_without_tucker, dry_run=True)
    assert stats["signals"]["regex_only"] >= 1
    assert "weak-text" not in stats["named_turns"]
    # Without a reader there is nothing to "not back" it: the cue stays free.
    stats = await v2run.run_speaker_v2(hearing, RecordingDB(), segments(), ROSTER, WITNESSES, "shadow",
                                       embed=fake_embed([]), dry_run=True)
    assert stats["named_turns"].get("weak-text") == 1 and "regex_only" not in stats["signals"]


async def test_nonspeech_turns_are_never_embedded_or_named():
    segs = segments()
    t = segs[-1].end_ms + 500
    segs.append(SimpleNamespace(idx=9, start_ms=t, end_ms=t + 90_000, text="You. You. You.",
                                diarization_label="C", source_method="unknown"))
    segs.append(SimpleNamespace(idx=10, start_ms=t + 91_000, end_ms=t + 181_000, text="word " * 200,
                                diarization_label="C", source_method="unknown"))
    seen: list[int] = []
    base = fake_embed(seen)

    def embed(url, ss):
        out = base(url, [s for s in ss if s.idx < 9])
        seen.extend(int(s.idx) for s in ss if s.idx >= 9)
        out.update({int(s.idx): _unit(VOICE["paula"]) for s in ss if s.idx >= 9})
        return out

    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url="x", title="t", date=None)
    stats = await v2run.run_speaker_v2(hearing, RecordingDB(), segs, ROSTER, WITNESSES, "shadow",
                                       embed=embed, complete=fake_complete, dry_run=True)
    assert 9 not in seen and 10 in seen  # sparse 90 s turn skipped, dense 90 s turn kept
    assert stats["nonspeech_turns"] == 1 and stats["nonspeech_minutes"] == 1.5


def _windowed_embed(calls):
    """Turn 8 sounds like Paula overall, but two of its three windows are Tucker."""
    base = fake_embed([])

    def embed(url, ss, return_windows=False):
        calls.append(return_windows)
        tv = base(url, ss)
        if not return_windows:
            return tv
        wins = {i: np.stack([v, v]) for i, v in tv.items()}
        wins[8] = np.stack([tv[8], _unit(VOICE["tucker"]), _unit(VOICE["tucker"])])
        return tv, wins
    return embed


async def test_mixed_guard_flag(monkeypatch):
    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url="x", title="t", date=None)
    calls: list[bool] = []
    off = await v2run.run_speaker_v2(hearing, RecordingDB(), segments(), ROSTER, WITNESSES, "shadow",
                                     embed=_windowed_embed(calls), complete=fake_complete, dry_run=True)
    assert calls == [False] and off["mixed_guard"] is False and off["mixed_dropped"] == 0
    monkeypatch.setattr(v2run, "get_settings", lambda: SimpleNamespace(
        openrouter_api_key="", speaker_v2_llm_model="test-model", speaker_v2_mixed_guard=True))
    on = await v2run.run_speaker_v2(hearing, RecordingDB(), segments(), ROSTER, WITNESSES, "shadow",
                                    embed=_windowed_embed(calls), complete=fake_complete, dry_run=True)
    assert calls == [False, True]
    assert on["mixed_dropped"] == 1 and on["mixed_dropped_minutes"] == round(10000 / 6e4, 1)
    assert on["named_total_turns"] == off["named_total_turns"] - 1


async def test_dry_run_and_off_write_nothing():
    db = RecordingDB()
    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url="x", title="t", date=None)
    assert await v2run.run_speaker_v2(hearing, db, segments(), ROSTER, WITNESSES, "off") == {"mode": "off"}
    assert db.sql == []
    stats = await v2run.run_speaker_v2(hearing, db, segments(), ROSTER, WITNESSES, "shadow",
                                       embed=fake_embed([]), complete=fake_complete, dry_run=True)
    assert stats["named_total_turns"] > 0
    assert all(s.lstrip().upper().startswith("SELECT") for s in db.sql)


async def test_live_mode_hands_the_named_turns_to_the_live_writer(monkeypatch):
    from legtrack_media.speakers.v2 import live

    got = []

    async def fake_apply(_db, hid, rows, replace_v1=False, intros=None):
        assert replace_v1 is False  # the worker default
        got.append((hid, rows))
        return {"written": len(rows)}

    monkeypatch.setattr(live, "apply_live", fake_apply)
    hearing = SimpleNamespace(id=uuid.uuid4(), audio_url="x", title="t", date=None)
    for mode, dry in (("shadow", False), ("live", True)):
        db = RecordingDB()
        await v2run.run_speaker_v2(hearing, db, segments(), ROSTER, WITNESSES, mode,
                                   embed=fake_embed([]), complete=fake_complete, dry_run=dry)
        assert got == [] and not any("transcript_segments" in s for s in db.sql)
    stats = await v2run.run_speaker_v2(hearing, RecordingDB(), segments(), ROSTER, WITNESSES, "live",
                                       embed=fake_embed([]), complete=fake_complete)
    assert stats["mode"] == "live" and stats["live"] == {"written": stats["named_total_turns"]}
    assert got[0][0] == hearing.id and {r["tier"] for r in got[0][1]} <= {"auto", "suggest"}


async def test_worker_pass_is_off_by_default_and_fail_isolated(monkeypatch):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from legtrack_media import worker
    from legtrack_media.config import Settings

    assert Settings.model_fields["speaker_v2_mode"].default == "off"
    load = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(v2run, "load_inputs", load)

    @asynccontextmanager
    async def scope():
        yield RecordingDB()

    monkeypatch.setattr(worker, "session_scope", scope)
    hearing = SimpleNamespace(id=uuid.uuid4())
    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(speaker_v2_mode="off"))
    await worker._speaker_v2_pass(hearing)
    load.assert_not_called()
    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(speaker_v2_mode="shadow"))
    await worker._speaker_v2_pass(hearing)  # the error is logged, never raised
    load.assert_called_once()


async def test_worker_pass_replaces_v1_only_when_the_setting_is_on(monkeypatch):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from legtrack_media import worker
    from legtrack_media.config import Settings

    assert Settings.model_fields["speaker_v2_replace_v1"].default is False
    monkeypatch.setattr(v2run, "load_inputs", AsyncMock(return_value=([], [], [])))
    got = []

    async def fake_run(*a, replace_v1=False, **kw):
        got.append(replace_v1)
        return {}

    monkeypatch.setattr(v2run, "run_speaker_v2", fake_run)

    @asynccontextmanager
    async def scope():
        yield RecordingDB()

    monkeypatch.setattr(worker, "session_scope", scope)
    hearing = SimpleNamespace(id=uuid.uuid4())
    for settings in (SimpleNamespace(speaker_v2_mode="live"),
                     SimpleNamespace(speaker_v2_mode="live", speaker_v2_replace_v1=False),
                     SimpleNamespace(speaker_v2_mode="live", speaker_v2_replace_v1=True)):
        monkeypatch.setattr(worker, "get_settings", lambda s=settings: s)
        await worker._speaker_v2_pass(hearing)
    assert got == [False, False, True]


DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")


@pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")
async def test_shadow_on_real_schema_leaves_attribution_untouched():
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from legtrack_media.db import Base
    from legtrack_media.models import (
        Hearing,
        SpeakerReviewQueue,
        SpeakerV2Turn,
        TranscriptSegment,
        VoiceLibraryV2,
        VoiceProfile,
    )

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        manual_leg = uuid.uuid4()
        async with AsyncSession(engine, expire_on_commit=False) as db:
            h = Hearing(id=uuid.uuid4(), audio_url="https://example.invalid/a.mp3", title="Senate Health",
                        ingest_status="matched", post_processing_flags={"sentinel": True})
            db.add(h)
            db.add(VoiceProfile(legislator_id=uuid.uuid4(), centroid=[1.0, 0.0]))
            await db.flush()
            for s in segments():
                db.add(TranscriptSegment(
                    hearing_id=h.id, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
                    diarization_label=s.diarization_label, source_method=s.source_method,
                    legislator_id=manual_leg if s.source_method == "manual" else None))
            await db.commit()

        async def snapshot(db):
            rows = (await db.execute(select(
                TranscriptSegment.idx, TranscriptSegment.legislator_id, TranscriptSegment.external_speaker_id,
                TranscriptSegment.source_method, TranscriptSegment.confidence, TranscriptSegment.evidence,
            ).order_by(TranscriptSegment.idx))).all()
            q = (await db.execute(select(func.count()).select_from(SpeakerReviewQueue))).scalar()
            vp = (await db.execute(select(VoiceProfile.id, VoiceProfile.centroid))).all()
            return [tuple(r) for r in rows], q, [tuple(r) for r in vp]

        async with AsyncSession(engine, expire_on_commit=False) as db:
            before = await snapshot(db)
            segs = list((await db.execute(select(TranscriptSegment).where(
                TranscriptSegment.hearing_id == h.id).order_by(TranscriptSegment.idx))).scalars())
        for _ in range(2):  # a re-run replaces, never duplicates
            async with AsyncSession(engine, expire_on_commit=False) as db:
                stats = await v2run.run_speaker_v2(h, db, segs, ROSTER, WITNESSES, "shadow",
                                                   embed=fake_embed([]), complete=fake_complete)
                await db.commit()
        _check(stats)
        async with AsyncSession(engine) as db:
            assert await snapshot(db) == before
            n = (await db.execute(select(func.count()).select_from(SpeakerV2Turn))).scalar()
            assert n == stats["named_total_turns"] > 0
            lib = (await db.execute(select(VoiceLibraryV2))).scalars().all()
            assert sorted((r.identity_key, r.n_turns, len(r.centroid)) for r in lib) == [
        ("ext:paula stone", 2, 192), ("leg:11111111-1111-1111-1111-111111111111", 1, 192)]
            cur = await db.get(Hearing, h.id)
            assert cur.post_processing_flags["sentinel"] is True
            assert cur.post_processing_flags["speaker_v2"]["named_total_turns"] == n
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")
async def test_library_lookup_leaves_out_re_ingests_of_the_same_video():
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from legtrack_media.db import Base
    from legtrack_media.models import Hearing, VoiceLibraryV2
    from legtrack_media.speakers.v2.library import LibraryStore

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        ids = {k: uuid.uuid4() for k in ("h", "same_sliq", "loser", "winner", "loser_sliq", "other")}
        spec = {  # name: (sliq_content_id, superseded_by)
            "h": ("100", ids["winner"]),          # h was itself superseded by winner
            "same_sliq": ("100", None),           # same SLIQ video
            "loser": (None, ids["h"]),            # a duplicate pointing at h
            "winner": ("200", None),
            "loser_sliq": ("200", None),          # shares winner's video: transitive twin
            "other": ("300", None),
        }
        async with AsyncSession(engine, expire_on_commit=False) as db:
            for k, (sl, sup) in spec.items():
                db.add(Hearing(id=ids[k], title=k, sliq_content_id=sl, superseded_by_hearing_id=sup))
            await db.flush()
            v = [1.0] + [0.0] * 191
            for k in ids:
                db.add(VoiceLibraryV2(identity_key=f"ext:{k}", display_name=k, hearing_id=ids[k],
                                      centroid=v, n_turns=2))
            await db.commit()
        async with AsyncSession(engine) as db:
            store = LibraryStore(db)
            twins = await store.twins(ids["h"])
            assert twins == {str(ids[k]) for k in ("h", "same_sliq", "loser", "winner", "loser_sliq")}
            ent, _ = await store.entries(ids["h"])
            assert set(ent) == {"ext:other"}
            assert await store.twins(ids["other"]) == {str(ids["other"])}

        # An archive row (no prod hearing) always counts, next to the person's
        # prod rows, and two of them for one identity are kept apart by ref.
        async with AsyncSession(engine, expire_on_commit=False) as db:
            w = [0.0, 1.0] + [0.0] * 190
            for ref in ("arc-1", "arc-2"):
                db.add(VoiceLibraryV2(identity_key="ext:h", display_name="h", hearing_id=None, ref=ref,
                                      centroid=w, n_turns=2, source="archive"))
            await db.commit()
        async with AsyncSession(engine) as db:
            store = LibraryStore(db)
            per, _ = await store.load()
            assert set(per["ext:h"]) == {str(ids["h"]), "ref:arc-1", "ref:arc-2"}
            ent, _ = await store.entries(ids["h"])
            assert set(ent) == {"ext:other", "ext:h"}
            assert float(ent["ext:h"][1]) > 0.99

        # A row from one anchor turn is flagged on load and needs a second that agrees.
        async with AsyncSession(engine, expire_on_commit=False) as db:
            db.add(VoiceLibraryV2(identity_key="ext:solo", display_name="solo", hearing_id=ids["other"],
                                  centroid=v, n_turns=1))
            await db.commit()
        async with AsyncSession(engine) as db:
            store = LibraryStore(db)
            ent, _ = await store.entries(ids["h"])
            assert ("ext:solo", str(ids["other"])) in store.single and "ext:solo" not in ent
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")
async def test_live_on_real_schema_names_unknown_segments_and_reverts():
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from legtrack_media.db import Base
    from legtrack_media.models import (
        ExternalSpeaker,
        Hearing,
        SpeakerReviewQueue,
        TranscriptSegment,
        TranscriptTurn,
    )
    from legtrack_media.speakers.v2.live import revert_live

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        manual_leg = uuid.uuid4()
        async with AsyncSession(engine, expire_on_commit=False) as db:
            h = Hearing(id=uuid.uuid4(), audio_url="https://example.invalid/a.mp3", title="Senate Health",
                        ingest_status="matched")
            db.add(h)
            await db.flush()
            for s in segments():
                db.add(TranscriptSegment(
                    hearing_id=h.id, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
                    diarization_label=s.diarization_label, source_method=s.source_method, confidence=0.9,
                    legislator_id=manual_leg if s.source_method == "manual" else None))
            for lab in ("B", "C"):
                db.add(SpeakerReviewQueue(hearing_id=h.id, diarization_label=lab, status="pending",
                                          candidates=[{"name": "Someone", "voice_profile_id": str(uuid.uuid4())}]))
            await db.commit()

        async def seg_state(db):
            return {r.idx: (r.source_method, r.legislator_id, r.external_speaker_id, r.confidence)
                    for r in (await db.execute(select(TranscriptSegment).where(
                        TranscriptSegment.hearing_id == h.id))).scalars()}

        async with AsyncSession(engine, expire_on_commit=False) as db:
            before = await seg_state(db)
            segs = list((await db.execute(select(TranscriptSegment).where(
                TranscriptSegment.hearing_id == h.id).order_by(TranscriptSegment.idx))).scalars())
        for _ in range(2):  # a re-run replaces its own names, never stacks them
            async with AsyncSession(engine, expire_on_commit=False) as db:
                stats = await v2run.run_speaker_v2(h, db, segs, ROSTER, WITNESSES, "live",
                                                   embed=fake_embed([]), complete=fake_complete)
                await db.commit()
        assert stats["live"]["written"] > 0
        async with AsyncSession(engine) as db:
            after = await seg_state(db)
            assert after[5] == before[5]  # the human verdict
            named = {i for i, v in after.items() if v[0] == "speaker_v2"}
            assert named and named <= {i for i, v in before.items() if v[0] == "unknown"}
            assert after[1][0] == "unknown" and after[7][1] == uuid.UUID(TUCKER)  # 1 is suggest tier
            paula = (await db.execute(select(ExternalSpeaker))).scalars().one()
            assert paula.display_name == "Paula Stone" and paula.created_by == "speaker_v2"
            assert all(after[i][2] == paula.id for i in named if i in (2, 3, 4, 8))
            q = {r.diarization_label: r.candidates for r in (await db.execute(select(SpeakerReviewQueue))).scalars()}
            assert [c["name"] for c in q["C"] if c.get("source") == "speaker_v2"] == ["Paula Stone"]
            assert len(q["C"]) == 2  # the voice candidate is kept, the v2 one not duplicated
            assert (await db.execute(select(TranscriptTurn))).scalars().first() is not None
        async with AsyncSession(engine) as db:
            assert await revert_live(db, h.id) == len(named)
            await db.commit()
        async with AsyncSession(engine) as db:
            assert await seg_state(db) == before
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")
async def test_replace_v1_overwrites_v1_names_and_the_revert_restores_them():
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from legtrack_media.db import Base
    from legtrack_media.models import Hearing, TranscriptSegment
    from legtrack_media.speakers.v2.live import revert_live

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        v1_leg, manual_leg = uuid.uuid4(), uuid.uuid4()
        v1_ev = {"similarity": 0.78, "model_version": "ecapa-voxceleb-1"}
        v1 = {1: v1_ev, 7: v1_ev, 8: None}  # 1 is suggest tier: v2 abstains there at auto
        async with AsyncSession(engine, expire_on_commit=False) as db:
            h = Hearing(id=uuid.uuid4(), audio_url="https://example.invalid/a.mp3", title="Senate Health",
                        ingest_status="matched")
            db.add(h)
            await db.flush()
            for s in segments():
                kw = {}
                if s.idx in v1:
                    kw = {"source_method": "voice_match", "legislator_id": v1_leg}
                    if v1[s.idx] is not None:
                        kw["evidence"] = v1[s.idx]
                elif s.source_method == "manual":
                    kw = {"source_method": "manual", "legislator_id": manual_leg}
                db.add(TranscriptSegment(
                    hearing_id=h.id, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
                    diarization_label=s.diarization_label, confidence=0.6,
                    **({"source_method": s.source_method} | kw)))
            await db.commit()

        async def seg_state(db):
            return {r.idx: (r.source_method, r.legislator_id, r.external_speaker_id, r.confidence, r.evidence)
                    for r in (await db.execute(select(TranscriptSegment).where(
                        TranscriptSegment.hearing_id == h.id))).scalars()}

        async def run(replace_v1):
            async with AsyncSession(engine, expire_on_commit=False) as db:
                segs = list((await db.execute(select(TranscriptSegment).where(
                    TranscriptSegment.hearing_id == h.id).order_by(TranscriptSegment.idx))).scalars())
                stats = await v2run.run_speaker_v2(h, db, segs, ROSTER, WITNESSES, "live", replace_v1=replace_v1,
                                                   embed=fake_embed([]), complete=fake_complete)
                await db.commit()
            async with AsyncSession(engine) as db:
                return stats, await seg_state(db)

        async with AsyncSession(engine) as db:
            before = await seg_state(db)
        stats, plain = await run(False)
        assert all(plain[i][:2] == ("voice_match", v1_leg) for i in v1)  # default: v1 names untouched
        for replace_v1 in (True, True, False):  # re-runs, and a later plain (worker) re-run keeps the reset
            stats, after = await run(replace_v1)
            assert stats["live"]["replaced_v1"] == 2
            assert after[7][:2] == ("speaker_v2", uuid.UUID(TUCKER)) and after[8][0] == "speaker_v2"
            assert after[1] == before[1]  # v2 abstained: the v1 name stays
            assert after[5] == before[5]  # the human verdict
            assert after[7][4]["prior"] == {"source_method": "voice_match", "legislator_id": str(v1_leg),
                                            "external_speaker_id": None, "evidence": v1_ev}
            assert "evidence" not in after[8][4]["prior"]
        async with AsyncSession(engine) as db:
            assert await revert_live(db, h.id) == sum(v[0] == "speaker_v2" for v in after.values())
            await db.commit()
        async with AsyncSession(engine) as db:
            assert await seg_state(db) == before
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest.mark.skipif(not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set")
async def test_apply_stored_replaces_v1_like_a_full_run_with_no_reader_call():
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from legtrack_media.db import Base
    from legtrack_media.models import Hearing, TranscriptSegment
    from legtrack_media.speakers.v2.live import StoredTurnsStale, apply_stored, revert_live

    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        v1_leg = uuid.uuid4()
        hs = []
        async with AsyncSession(engine, expire_on_commit=False) as db:
            for _ in range(2):  # one gets a full --replace-v1 run, the other a plain run + apply_stored
                h = Hearing(id=uuid.uuid4(), audio_url="https://example.invalid/a.mp3", title="Senate Health",
                            ingest_status="matched", ingest_status_at=datetime.now(UTC) - timedelta(days=1))
                db.add(h)
                await db.flush()
                for s in segments():
                    v1 = s.idx in (1, 7, 8)
                    db.add(TranscriptSegment(
                        hearing_id=h.id, idx=s.idx, start_ms=s.start_ms, end_ms=s.end_ms, text=s.text,
                        diarization_label=s.diarization_label, confidence=0.6,
                        source_method="voice_match" if v1 else s.source_method,
                        legislator_id=v1_leg if v1 or s.source_method == "manual" else None,
                        evidence={"similarity": 0.7} if v1 else None))
                hs.append(h)
            await db.commit()

        async def seg_state(db, h):
            # fake_embed adds fresh noise per run, so voice scores differ by a hair between runs;
            # each hearing's self_identified receipt carries its own hearing_id.
            def norm(ev: dict) -> dict:
                out = {}
                for k, v in (ev or {}).items():
                    if k in ("run_at", "score"):
                        continue
                    if k == "self_identified" and isinstance(v, dict):
                        assert v.get("hearing_id") == str(h.id)
                        out[k] = {**v, "hearing_id": "<hearing>"}
                    else:
                        out[k] = v
                return out

            return {r.idx: (r.source_method, r.legislator_id, r.external_speaker_id, norm(r.evidence))
                    for r in (await db.execute(select(TranscriptSegment).where(
                        TranscriptSegment.hearing_id == h.id))).scalars()}

        async def run(h, replace_v1):
            async with AsyncSession(engine, expire_on_commit=False) as db:
                segs = list((await db.execute(select(TranscriptSegment).where(
                    TranscriptSegment.hearing_id == h.id).order_by(TranscriptSegment.idx))).scalars())
                await v2run.run_speaker_v2(h, db, segs, ROSTER, WITNESSES, "live", replace_v1=replace_v1,
                                           embed=fake_embed([]), complete=fake_complete)
                await db.commit()

        full, applied = hs
        async with AsyncSession(engine) as db:
            before = await seg_state(db, applied)
        await run(full, True)
        await run(applied, False)
        async with AsyncSession(engine) as db:
            assert (await seg_state(db, applied))[7][0] == "voice_match"  # the plain run left v1 alone
            out = await apply_stored(db, applied.id, replace_v1=True)
            await db.commit()
        assert out["replaced_v1"] == 2 and out["auto_turns"] > 0
        async with AsyncSession(engine) as db:
            assert await seg_state(db, applied) == await seg_state(db, full)
            with pytest.raises(StoredTurnsStale):
                await apply_stored(db, applied.id, replace_v1=True, since=datetime.now(UTC) + timedelta(hours=1))
            (await db.get(Hearing, applied.id)).ingest_status_at = datetime.now(UTC) + timedelta(minutes=1)
            await db.flush()
            with pytest.raises(StoredTurnsStale):  # the transcript changed after the v2 run
                await apply_stored(db, applied.id, replace_v1=True)
            await db.rollback()
        async with AsyncSession(engine) as db:
            await revert_live(db, applied.id)
            await db.commit()
        async with AsyncSession(engine) as db:
            after = await seg_state(db, applied)
            assert all(after[i] == before[i] for i in (1, 5, 7, 8))  # v1 names back, human untouched
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


def _interim(monkeypatch, members, session="2026F", start="2026-05-07"):
    from legtrack_media import platform
    calls = []

    async def fake(code, as_of=None, jurisdiction=None, session_code=None):
        calls.append((code, session_code))
        return members

    monkeypatch.setattr(platform, "get_committee_members", fake)
    monkeypatch.setattr(v2run, "get_settings", lambda: SimpleNamespace(
        speaker_v2_interim_session=session, speaker_v2_interim_from=start))
    return calls


ALC = {"committee": {"arkleg_committee_id": "000", "name": "ARKANSAS LEGISLATIVE COUNCIL (ALC)"},
       "description": "ARKANSAS LEGISLATIVE COUNCIL (ALC)"}
CO_CHAIRS = [{"legislator_id": "a", "role": "co_chair", "chamber": "S"},
             {"legislator_id": "b", "role": "co_chair", "chamber": "H"},
             {"legislator_id": "c", "role": None, "chamber": "H"}]


async def test_interim_roster_reads_the_configured_session_for_recent_hearings(monkeypatch):
    from datetime import date
    calls = _interim(monkeypatch, CO_CHAIRS)
    h = SimpleNamespace(date=date(2026, 10, 16), title="ARKANSAS LEGISLATIVE COUNCIL (ALC)")
    assert await v2run.interim_roster(h, ALC, "AR") == {"a": "co_chair", "b": "co_chair", "c": "member"}
    assert calls == [("000", "2026F")]


async def test_interim_roster_is_off_unset_or_before_the_start(monkeypatch):
    from datetime import date
    calls = _interim(monkeypatch, CO_CHAIRS)
    # ArkLeg keeps no officer history: a hearing before the start may have had other officers.
    assert await v2run.interim_roster(SimpleNamespace(date=date(2026, 3, 20), title="ALC"), ALC, "AR") == {}
    _interim(monkeypatch, CO_CHAIRS, session="")
    assert await v2run.interim_roster(SimpleNamespace(date=date(2026, 10, 16), title="ALC"), ALC, "AR") == {}
    assert await v2run.interim_roster(SimpleNamespace(date=date(2026, 10, 16), title="ALC"), {}, "AR") == {}
    assert calls == []


async def test_interim_roster_drops_one_chamber_chair_at_a_joint_meeting(monkeypatch):
    from datetime import date
    _interim(monkeypatch, [{"legislator_id": "a", "role": "chair", "chamber": "S"},
                           {"legislator_id": "c", "role": "vice_chair", "chamber": "S"}])
    detail = {"committee": {"arkleg_committee_id": "430", "name": "PUBLIC HEALTH, WELFARE AND LABOR COMMITTEE - SENATE"},
              "description": "PUBLIC HEALTH WELFARE AND LABOR COMMITTEE-SENATE AND HOUSE"}
    h = SimpleNamespace(date=date(2026, 7, 1), title=detail["description"])
    # The House chair may preside: members stay, the Senate chair is not a chair source.
    assert await v2run.interim_roster(h, detail, "AR") == {"a": "member", "c": "vice_chair"}
