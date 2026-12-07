"""Clip framing pass — V1 static 9x16 smart crop (specs/clip-feed-vertical-crop.md).

For each pending clip-feed moment, sample frames across the moment's video span,
detect faces (OpenCV YuNet), and decide ONE full-height 9:16 crop window:

  * ``framed``    — exactly one DOMINANT face, STABLE across the span, on a
                    moment whose speaker identity is already verified (the
                    parent spec's speaker gate). ``crop_center_x`` is the
                    window's horizontal center as a fraction of source width.
  * ``letterbox`` — anything below the bar: unverified speaker, no faces,
                    multiple similar faces (wide dais shot), unstable positions
                    (camera cuts / movement). Clients render the full frame.
                    This is product behavior, not an error.
  * ``failed``    — the analysis itself errored (download, decode). Terminal
                    until manually reset — the sweep never retries a failure
                    loop.

THE TRUST BAR (the spec's kill condition): framing the WRONG person under a
named caption is misattribution with pixels. V1 therefore frames only when the
visual evidence is unambiguous AND the moment's speaker is verified; every
close call letterboxes. Thresholds start strict and are env-tunable.

The decision core (``decide_framing``) is pure and unit-tested; video I/O
(ffmpeg frame sampling) and the detector are isolated in ``analyze_span``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import statistics
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select, update

from .db import session_scope
from .models import Hearing, HearingMoment

log = logging.getLogger("media.framing")

# --- Tunables (strict defaults; env-overridable without a redeploy) ----------

# One sampled frame every N seconds across the span, capped.
SAMPLE_INTERVAL_S = float(os.environ.get("FRAMING_SAMPLE_INTERVAL", "2.0"))
MAX_SAMPLES = int(os.environ.get("FRAMING_MAX_SAMPLES", "60"))
# Fraction of sampled frames that must contain at least one face.
MIN_FACE_FRAMES = float(os.environ.get("FRAMING_MIN_FACE_FRAMES", "0.6"))
# The largest face must be at least this many times the area of the runner-up
# in a frame, else the frame is ambiguous (wide dais shot).
DOMINANCE_RATIO = float(os.environ.get("FRAMING_DOMINANCE", "1.8"))
# Fraction of face-bearing frames that must be unambiguous AND clustered.
MIN_STABLE_FRACTION = float(os.environ.get("FRAMING_STABLE_FRACTION", "0.7"))
# Max standard deviation of the dominant face's center-x (fraction of width)
# for the span to count as one static shot.
MAX_CENTER_STDEV = float(os.environ.get("FRAMING_MAX_STDEV", "0.08"))
# Overall confidence bar: stable unambiguous frames / all sampled frames.
MIN_CONFIDENCE = float(os.environ.get("FRAMING_MIN_CONFIDENCE", "0.7"))
# YuNet per-detection score threshold.
FACE_SCORE_THRESHOLD = float(os.environ.get("FRAMING_FACE_SCORE", "0.7"))
FFMPEG_TIMEOUT_S = int(os.environ.get("FRAMING_FFMPEG_TIMEOUT", "180"))

# --- YuNet model (lazy download, sha-pinned — the ecapa precedent) -----------

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_PATH = Path(os.environ.get("FRAMING_MODEL_PATH", "./models/face_detection_yunet_2023mar.onnx"))


def _ensure_model() -> Path:
    if YUNET_PATH.exists():
        return YUNET_PATH
    YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading YuNet face model to %s", YUNET_PATH)
    tmp = YUNET_PATH.with_suffix(".onnx.tmp")
    urllib.request.urlretrieve(YUNET_URL, tmp)  # noqa: S310 — pinned https URL
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != YUNET_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"YuNet model sha mismatch: {digest}")
    tmp.rename(YUNET_PATH)
    return YUNET_PATH


# --- Pure decision core -------------------------------------------------------


@dataclass
class Face:
    """One detected face box in a sampled frame (pixels)."""

    x: float
    y: float
    w: float
    h: float


@dataclass
class FramingResult:
    status: str  # 'framed' | 'letterbox'
    crop_center_x: float | None
    confidence: float
    detail: dict


def nine_sixteen_half_width(frame_w: int, frame_h: int) -> float:
    """Half of the 9:16 window's width as a fraction of source width. The V1
    window is the FULL source height, so its pixel width is h*9/16."""
    if frame_w <= 0 or frame_h <= 0:
        return 0.5
    return min(0.5, (frame_h * 9 / 16) / frame_w / 2)


def decide_framing(
    frames: list[list[Face]],
    frame_w: int,
    frame_h: int,
) -> FramingResult:
    """The trust bar, as a pure function over per-frame face detections.
    Every below-bar outcome letterboxes with a machine-readable reason."""
    total = len(frames)
    if total == 0:
        return FramingResult("letterbox", None, 0.0, {"reason": "no_samples"})

    face_frames = [f for f in frames if f]
    if len(face_frames) / total < MIN_FACE_FRAMES:
        return FramingResult(
            "letterbox", None, 0.0,
            {"reason": "too_few_face_frames", "face_frames": len(face_frames), "samples": total},
        )

    # Per face-bearing frame: the dominant face, or None when ambiguous.
    centers: list[float] = []
    ambiguous = 0
    for faces in face_frames:
        ordered = sorted(faces, key=lambda f: f.w * f.h, reverse=True)
        biggest = ordered[0]
        if len(ordered) > 1 and biggest.w * biggest.h < DOMINANCE_RATIO * (
            ordered[1].w * ordered[1].h
        ):
            ambiguous += 1
            continue
        centers.append((biggest.x + biggest.w / 2) / frame_w)

    detail: dict = {
        "samples": total,
        "face_frames": len(face_frames),
        "unambiguous": len(centers),
        "ambiguous": ambiguous,
    }
    if not centers or len(centers) / len(face_frames) < MIN_STABLE_FRACTION:
        return FramingResult("letterbox", None, 0.0, {**detail, "reason": "ambiguous_faces"})

    stdev = statistics.pstdev(centers) if len(centers) > 1 else 0.0
    detail["center_stdev"] = round(stdev, 4)
    if stdev > MAX_CENTER_STDEV:
        return FramingResult("letterbox", None, 0.0, {**detail, "reason": "unstable_position"})

    confidence = len(centers) / total
    detail["confidence"] = round(confidence, 3)
    if confidence < MIN_CONFIDENCE:
        return FramingResult("letterbox", None, confidence, {**detail, "reason": "low_confidence"})

    half = nine_sixteen_half_width(frame_w, frame_h)
    center = statistics.median(centers)
    detail["raw_center"] = round(center, 4)
    clamped = min(1 - half, max(half, center))
    return FramingResult("framed", round(clamped, 4), round(confidence, 3), detail)


# --- Video I/O + detector (isolated; runs in a thread) ------------------------


def _sample_frames(video_url: str, start_ms: int, end_ms: int, tmpdir: str) -> list[Path]:
    """Extract JPEG samples from the span via ffmpeg's HTTP seeking. One
    process for the whole span; frames land as f_%03d.jpg."""
    start_s = max(0.0, start_ms / 1000)
    dur_s = max(1.0, (end_ms - start_ms) / 1000)
    n = min(MAX_SAMPLES, max(3, int(dur_s / SAMPLE_INTERVAL_S)))
    fps = n / dur_s
    out = Path(tmpdir) / "f_%03d.jpg"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.2f}", "-t", f"{dur_s:.2f}",
        "-i", video_url,
        "-vf", f"fps={fps:.5f},scale=640:-2",
        "-q:v", "5", str(out),
    ]
    subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT_S, capture_output=True)
    return sorted(Path(tmpdir).glob("f_*.jpg"))


def analyze_span(video_url: str, start_ms: int, end_ms: int) -> FramingResult:
    """Sample the span, detect faces, decide. Synchronous + CPU-bound — the
    caller runs it in a thread. Raises on I/O failure (caller marks 'failed')."""
    import cv2  # heavy import, deferred so unit tests of the core need no cv2

    model = _ensure_model()
    with tempfile.TemporaryDirectory(prefix="framing-") as tmpdir:
        paths = _sample_frames(video_url, start_ms, end_ms, tmpdir)
        if not paths:
            raise RuntimeError("ffmpeg produced no frames")

        first = cv2.imread(str(paths[0]))
        if first is None:
            raise RuntimeError("could not decode sampled frame")
        frame_h, frame_w = first.shape[:2]
        detector = cv2.FaceDetectorYN.create(
            str(model), "", (frame_w, frame_h), FACE_SCORE_THRESHOLD
        )

        frames: list[list[Face]] = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                frames.append([])
                continue
            h, w = img.shape[:2]
            if (w, h) != (frame_w, frame_h):
                detector.setInputSize((w, h))
                frame_w, frame_h = w, h
            _, faces = detector.detect(img)
            frames.append(
                [Face(float(f[0]), float(f[1]), float(f[2]), float(f[3])) for f in faces]
                if faces is not None
                else []
            )
        return decide_framing(frames, frame_w, frame_h)


# --- The sweep ----------------------------------------------------------------


async def frame_pending_moments(
    batch: int = 10,
    analyze=analyze_span,
) -> dict:
    """Process up to ``batch`` pending moments. The verified-speaker gate runs
    FIRST and costs nothing (no video touched): V1 frames only moments whose
    speaker identity the parent pipeline verified — pixels stay tied to the
    named caption. ``analyze`` is injectable for tests."""
    counters = {"framed": 0, "letterbox": 0, "failed": 0, "pending_left": 0}

    async with session_scope() as db:
        rows = (
            await db.execute(
                select(HearingMoment, Hearing.video_url)
                .join(Hearing, Hearing.id == HearingMoment.hearing_id)
                # Superseded duplicate hearings (0021) are hidden from every
                # read — don't burn analysis time framing their moments.
                .where(
                    HearingMoment.framing_status == "pending",
                    Hearing.superseded_by_hearing_id.is_(None),
                )
                .order_by(HearingMoment.id.asc())
                .limit(batch)
            )
        ).all()
    if not rows:
        return counters

    for moment, video_url in rows:
        status: str
        result: FramingResult | None = None
        error: str | None = None

        if moment.legislator_id is None and moment.external_speaker_id is None:
            status = "letterbox"
            result = FramingResult(
                "letterbox", None, 0.0, {"reason": "unverified_speaker"}
            )
        elif not video_url:
            status = "letterbox"
            result = FramingResult("letterbox", None, 0.0, {"reason": "no_video"})
        else:
            try:
                result = await asyncio.to_thread(
                    analyze, video_url, moment.start_ms, moment.end_ms
                )
                status = result.status
            except Exception as exc:  # noqa: BLE001 — one bad span never stalls the sweep
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("framing failed for moment %s: %s", moment.id, error)

        async with session_scope() as db:
            await db.execute(
                update(HearingMoment)
                .where(HearingMoment.id == moment.id)
                .values(
                    framing_status=status,
                    crop_center_x=result.crop_center_x if result else None,
                    framing_confidence=result.confidence if result else None,
                    framing_detail=(result.detail if result else {"error": error}),
                    framed_at=func.now(),
                )
            )
        counters[status] += 1

    async with session_scope() as db:
        counters["pending_left"] = (
            await db.execute(
                select(func.count())
                .select_from(HearingMoment)
                .where(HearingMoment.framing_status == "pending")
            )
        ).scalar_one()
    return counters
