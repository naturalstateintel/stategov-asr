"""The clip-framing trust bar, pinned by tests (specs/clip-feed-vertical-crop.md).

The kill condition: framing the WRONG person under a named caption. Every
below-bar outcome must letterbox — no faces, ambiguous faces (wide dais shot),
unstable positions (camera cuts), low coverage. `decide_framing` is pure (no
cv2, no network); the sweep test injects a stub analyzer and exercises the
cheap verified-speaker short-circuit + status writes against real Postgres.
"""

from __future__ import annotations

import os
import uuid

import pytest

from legtrack_media.framing import (
    Face,
    FramingResult,
    decide_framing,
    nine_sixteen_half_width,
)

W, H = 640, 360  # 16:9 sample frame


def face(cx: float, area_w: float = 80, area_h: float = 80) -> Face:
    """A face box centered at cx (fraction of frame width)."""
    return Face(x=cx * W - area_w / 2, y=100, w=area_w, h=area_h)


def frames_of(*per_frame: list[Face]) -> list[list[Face]]:
    return list(per_frame)


class TestDecideFraming:
    def test_single_stable_face_frames_at_its_center(self):
        frames = [[face(0.7)] for _ in range(10)]
        r = decide_framing(frames, W, H)
        assert r.status == "framed"
        assert r.crop_center_x == pytest.approx(0.7, abs=0.01)
        assert r.confidence == 1.0

    def test_no_faces_letterboxes(self):
        r = decide_framing([[] for _ in range(10)], W, H)
        assert r.status == "letterbox"
        assert r.detail["reason"] == "too_few_face_frames"
        assert r.crop_center_x is None

    def test_two_similar_faces_letterboxes(self):
        # A wide dais shot: two similar-size faces — ambiguous, never guess.
        frames = [[face(0.3), face(0.7)] for _ in range(10)]
        r = decide_framing(frames, W, H)
        assert r.status == "letterbox"
        assert r.detail["reason"] == "ambiguous_faces"

    def test_clearly_dominant_face_frames_despite_a_small_second_face(self):
        frames = [[face(0.6, 100, 100), face(0.2, 40, 40)] for _ in range(10)]
        r = decide_framing(frames, W, H)
        assert r.status == "framed"
        assert r.crop_center_x == pytest.approx(0.6, abs=0.01)

    def test_unstable_position_letterboxes(self):
        # The dominant face jumps around (camera cuts): stdev over the bar.
        frames = [[face(0.2)], [face(0.8)], [face(0.2)], [face(0.8)], [face(0.5)]]
        r = decide_framing(frames, W, H)
        assert r.status == "letterbox"
        assert r.detail["reason"] == "unstable_position"

    def test_low_face_coverage_letterboxes(self):
        # Faces in only 3 of 10 samples — below MIN_FACE_FRAMES.
        frames = [[face(0.5)]] * 3 + [[]] * 7
        r = decide_framing(frames, W, H)
        assert r.status == "letterbox"
        assert r.detail["reason"] == "too_few_face_frames"

    def test_center_clamps_so_the_window_fits(self):
        # Face hugging the right edge: the 9:16 window cannot extend past it.
        frames = [[face(0.98)] for _ in range(10)]
        r = decide_framing(frames, W, H)
        assert r.status == "framed"
        half = nine_sixteen_half_width(W, H)
        assert r.crop_center_x == pytest.approx(1 - half, abs=0.001)

    def test_empty_input_letterboxes(self):
        r = decide_framing([], W, H)
        assert r.status == "letterbox"
        assert r.detail["reason"] == "no_samples"

    def test_half_width_math(self):
        # 16:9 source: window width = h*9/16 = 202.5px of 640 → half ≈ 0.158.
        assert nine_sixteen_half_width(640, 360) == pytest.approx(0.158, abs=0.001)
        # Degenerate dims fall back to the full frame (harmless clamp).
        assert nine_sixteen_half_width(0, 0) == 0.5


# --- Sweep integration (real Postgres; mirrors test_moments_db harness) -------

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
db_only = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)


@pytest.fixture
async def engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    import legtrack_media.models  # noqa: F401
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


@pytest.fixture
async def sessionmaker_override(engine, monkeypatch):
    from contextlib import asynccontextmanager

    from sqlalchemy.ext.asyncio import async_sessionmaker

    import legtrack_media.framing as framing_mod

    factory = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def _scope():
        async with factory() as s:
            yield s
            await s.commit()

    monkeypatch.setattr(framing_mod, "session_scope", _scope)
    return factory


async def _seed(factory, *, legislator_id=None, video_url="https://cdn.example/h.mp4"):
    from legtrack_media.models import Hearing, HearingMoment

    async with factory() as s:
        h = Hearing(
            arkleg_hearing_id=f"t-{uuid.uuid4()}",
            ingest_status="matched",
            jurisdiction="AR",
            title="Test Committee",
            video_url=video_url,
        )
        s.add(h)
        await s.flush()
        m = HearingMoment(
            hearing_id=h.id, idx=0, start_ms=10_000, end_ms=60_000,
            seg_start_idx=0, seg_end_idx=2, title="Discussion of HB1",
            kind="bill_discussion", quote="hello", legislator_id=legislator_id,
            source_method="manual" if legislator_id else "unknown",
        )
        s.add(m)
        await s.commit()
        return m.id


@db_only
async def test_sweep_gates_and_writes(sessionmaker_override):
    from sqlalchemy import select

    from legtrack_media.framing import frame_pending_moments
    from legtrack_media.models import HearingMoment

    factory = sessionmaker_override
    leg = uuid.uuid4()
    framed_id = await _seed(factory, legislator_id=leg)
    unverified_id = await _seed(factory, legislator_id=None)
    no_video_id = await _seed(factory, legislator_id=leg, video_url=None)
    error_id = await _seed(factory, legislator_id=leg)

    calls: list[str] = []

    def stub_analyze(video_url: str, start_ms: int, end_ms: int) -> FramingResult:
        calls.append(video_url)
        if len(calls) > 1:
            raise RuntimeError("boom")
        return FramingResult("framed", 0.62, 0.9, {"samples": 10})

    counters = await frame_pending_moments(batch=10, analyze=stub_analyze)
    assert counters == {"framed": 1, "letterbox": 2, "failed": 1, "pending_left": 0}
    # The unverified + no-video rows never touched video (cheap gate first).
    assert len(calls) == 2

    async with factory() as s:
        rows = {m.id: m for m in (await s.execute(select(HearingMoment))).scalars()}
    assert rows[framed_id].framing_status == "framed"
    assert rows[framed_id].crop_center_x == 0.62
    assert rows[framed_id].framing_confidence == 0.9
    assert rows[framed_id].framed_at is not None
    assert rows[unverified_id].framing_status == "letterbox"
    assert rows[unverified_id].framing_detail["reason"] == "unverified_speaker"
    assert rows[no_video_id].framing_status == "letterbox"
    assert rows[no_video_id].framing_detail["reason"] == "no_video"
    assert rows[error_id].framing_status == "failed"
    assert "boom" in rows[error_id].framing_detail["error"]

    # A second sweep finds nothing pending (failed is terminal, no retry loop).
    counters2 = await frame_pending_moments(batch=10, analyze=stub_analyze)
    assert counters2 == {"framed": 0, "letterbox": 0, "failed": 0, "pending_left": 0}
    assert len(calls) == 2
