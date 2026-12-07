"""SpeechBrain ECAPA-TDNN wrapper for v2.

Ported from v1 `stateleg-api/speaker_pipeline/voice_embeddings.py` with
Firestore-free shape and Bunny URL audio source. Same math, same model.

Public API:
    extract_speaker_embeddings_from_url(audio_url, segments) ->
        dict[label, list[192-dim embeddings]]
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MIN_SEGMENT_DURATION = 1.0
MAX_SEGMENT_DURATION = 30.0
MAX_SEGMENTS_PER_SPEAKER = 10
MIN_EMBEDDINGS_PER_SPEAKER = 2
EMBEDDING_DIM = 192

_classifier: Any | None = None


def _get_classifier():
    """Lazy-load the ECAPA-TDNN encoder. Returns None when unavailable."""
    global _classifier
    if _classifier is not None:
        return _classifier
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        logger.warning("speechbrain not installed; voice embedding disabled")
        return None
    cache_dir = os.environ.get("ECAPA_MODEL_DIR", "./models/ecapa-tdnn")
    try:
        _classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=cache_dir,
            run_opts={"device": "cpu"},
        )
        logger.info("Loaded ECAPA-TDNN model from %s", cache_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load ECAPA-TDNN: %s", exc)
        return None
    return _classifier


def _load_audio(audio_path: str):
    """Load audio → (waveform tensor (1, samples), sample_rate=16000 mono)."""
    import soundfile as sf
    import torch

    wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(wav_fd)
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-i", audio_path,
                "-ar", "16000", "-ac", "1",
                "-f", "wav", "-y", wav_path,
            ],
            capture_output=True, timeout=180,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg conversion failed: {result.stderr[:300].decode(errors='ignore')}"
            )
        data, sample_rate = sf.read(wav_path, dtype="float32")
        waveform = torch.from_numpy(data).unsqueeze(0)  # (1, samples)
        return waveform, sample_rate
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def _extract_from_waveform(
    waveform, sample_rate: int, start_sec: float, end_sec: float, classifier
) -> list[float] | None:
    if end_sec - start_sec < MIN_SEGMENT_DURATION:
        return None
    try:
        start_frame = int(start_sec * sample_rate)
        end_frame = int(end_sec * sample_rate)
        max_frames = int(MAX_SEGMENT_DURATION * sample_rate)
        if end_frame - start_frame > max_frames:
            end_frame = start_frame + max_frames
        segment = waveform[:, start_frame:end_frame]
        peak = segment.abs().max()
        if peak > 0:
            segment = segment / peak
        embedding = classifier.encode_batch(segment)
        out = embedding.squeeze().tolist()
        if isinstance(out, list) and len(out) == EMBEDDING_DIM:
            return out
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("embedding extract failed (%.2f-%.2f): %s", start_sec, end_sec, exc)
        return None


DOWNLOAD_TRIES = 3
DOWNLOAD_DEADLINE_S = 600


def _download_audio(url: str, dest_dir: Path) -> Path:
    """Stream the full audio file to local disk. Bunny is fast (<5s for 100MB)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Use the URL basename so the file is recognizable for debugging.
    name = url.rsplit("/", 1)[-1] or "audio.mp3"
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    # Write to a side file and rename, so a failed download (disk full, dropped
    # connection) never leaves a truncated file that the cache check above reuses.
    # A dropped connection resumes from the bytes already on disk (Range), up
    # to DOWNLOAD_TRIES times. The deadline stops a trickling download, so a
    # stalled CDN fails the hearing cleanly instead of holding the worker.
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)  # a killed process can leave one behind
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_S
    try:
        for attempt in range(1, DOWNLOAD_TRIES + 1):
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else None
            try:
                with httpx.stream("GET", url, timeout=120, headers=headers) as resp:
                    resp.raise_for_status()
                    if have and resp.status_code != 206:
                        have = 0  # the server ignored the range: start over
                    with part.open("ab" if have else "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1 << 20):
                            f.write(chunk)
                            if time.monotonic() > deadline:
                                raise TimeoutError(f"audio download passed {DOWNLOAD_DEADLINE_S}s: {url}")
                break
            except httpx.TransportError as exc:
                if attempt == DOWNLOAD_TRIES or time.monotonic() > deadline:
                    raise
                logger.warning("audio download dropped (try %d of %d, %d bytes so far): %s",
                               attempt, DOWNLOAD_TRIES, part.stat().st_size if part.exists() else 0, exc)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def extract_speaker_embeddings_from_url(
    audio_url: str,
    segments: list[dict[str, Any]],
    *,
    tmp_dir: Path | None = None,
    min_embeddings: int = MIN_EMBEDDINGS_PER_SPEAKER,
) -> dict[str, list[list[float]]]:
    """Download audio, group segments by `speaker` label, extract up to
    MAX_SEGMENTS_PER_SPEAKER embeddings per speaker.

    `segments` is a list of dicts with at least: `speaker` (label),
    `start_ms` (int), `end_ms` (int).

    Returns `{label: [embedding, embedding, ...]}`. Labels with fewer
    than `min_embeddings` valid embeddings are dropped. The default
    (MIN_EMBEDDINGS_PER_SPEAKER=2) is the worker's enqueue floor — a single
    short window is too noisy to seed a profile cold. Pass `min_embeddings=1`
    from the operator confirm path, where one vetted clean turn is exactly the
    one clip we want to enroll.
    """
    if not segments:
        return {}
    classifier = _get_classifier()
    if classifier is None:
        return {}

    tmp = tmp_dir or Path(os.environ.get("TMPDIR", "/tmp")) / "media-audio"
    audio_path = _download_audio(audio_url, tmp)

    waveform, sample_rate = _load_audio(str(audio_path))

    # Group + sort by duration desc
    by_label: dict[str, list[dict[str, Any]]] = {}
    for s in segments:
        label = s.get("speaker") or s.get("diarization_label")
        if not label:
            continue
        by_label.setdefault(label, []).append(s)

    result: dict[str, list[list[float]]] = {}
    for label, segs in by_label.items():
        ordered = sorted(
            segs,
            key=lambda s: int(s.get("end_ms", 0)) - int(s.get("start_ms", 0)),
            reverse=True,
        )[:MAX_SEGMENTS_PER_SPEAKER]
        embeddings: list[list[float]] = []
        for s in ordered:
            emb = _extract_from_waveform(
                waveform,
                sample_rate,
                int(s.get("start_ms", 0)) / 1000.0,
                int(s.get("end_ms", 0)) / 1000.0,
                classifier,
            )
            if emb is not None:
                embeddings.append(emb)
        if len(embeddings) >= min_embeddings:
            result[label] = embeddings

    return result


def coerce_vectors(raw: Any) -> list[list[float]]:
    """Defensively normalize a STORED embeddings blob into a clean list of
    `EMBEDDING_DIM`-length float vectors.

    Stored embeddings (`speaker_review_queue.embeddings` JSONB,
    `voice_enrollment_clips.embedding`) have drifted in shape over migrations —
    some legacy rows hold a bare scalar or a wrong-dimension/`null`-laced vector,
    which crashes naive centroid/cohesion math (`cannot get array length of a
    scalar`). This is the single choke point every stored-embedding read should
    pass through. It drops anything malformed rather than raising:
      - a bare scalar / non-list            -> []
      - a single flat vector (list[float])  -> wrapped to [[...]]
      - vectors of the wrong dimension      -> dropped
      - vectors with non-finite values      -> dropped
    """
    if raw is None:
        return []
    # A single flat vector arrives as list[number]; wrap it so the loop below
    # treats it as one vector rather than 192 scalars.
    if isinstance(raw, list) and raw and all(isinstance(x, (int, float)) for x in raw):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[list[float]] = []
    for vec in raw:
        if not isinstance(vec, list) or len(vec) != EMBEDDING_DIM:
            continue
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vec):
            continue
        out.append([float(x) for x in vec])
    return out


__all__ = [
    "extract_speaker_embeddings_from_url",
    "coerce_vectors",
    "EMBEDDING_DIM",
]
