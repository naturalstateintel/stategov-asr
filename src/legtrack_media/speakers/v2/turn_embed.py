"""Per-turn ECAPA voice vectors (speaker-ID v2), CPU.

Recipe (research embed_v2 + eval_voice.turn_vectors): every turn >= 1.5 s is cut
into consecutive windows of <= 8 s, a trailing piece under 1.5 s is dropped,
each window is peak-normalised and embedded, and the turn vector is the unit
mean of the unit window vectors. Same encoder and model cache as the label-level
matcher (speakers/embeddings.py). Vectors never leave this process except into
our own Postgres.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..embeddings import EMBEDDING_DIM, _download_audio, _get_classifier

log = logging.getLogger("media.speaker_v2.embed")

SR = 16000
MIN_S = 1.5
WIN_S = 8.0
# Small batches: ~10% faster than one-at-a-time on CPU; 16 was pathologically
# slow in a local check (memory pressure), so keep it modest.
BATCH = 4


def _decode_memmap(path: str, raw_path: Path, *, max_seconds: float | None = None) -> np.ndarray:
    """One ffmpeg decode to 16 kHz mono float32 on disk, mapped read-only.

    Capping at the last turn's end avoids decoding hours of trailing silence on
    runaway streams, and memmapping keeps peak RAM flat instead of holding 2x
    the full uncompressed waveform in stdout buffers.
    """
    cmd = ["ffmpeg", "-v", "error", "-i", path]
    if max_seconds is not None and max_seconds > 0:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-y", str(raw_path)]
    subprocess.run(cmd, capture_output=True, check=True, timeout=900)
    size = raw_path.stat().st_size
    if size < 4:
        return np.empty(0, dtype=np.float32)
    return np.memmap(raw_path, dtype=np.float32, mode="r", shape=(size // 4,))


def _decode(path: str) -> np.ndarray:
    """One ffmpeg decode to 16 kHz mono float32 (legacy helper)."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=900,
    ).stdout
    return np.frombuffer(raw, np.float32)


def windows(turns: list[tuple[int, int, int]], n_samples: int) -> list[tuple[int, int, int]]:
    """(idx, start_ms, end_ms) turns -> (idx, a, b) sample windows per the recipe."""
    out = []
    for idx, start_ms, end_ms in turns:
        s, e = start_ms / 1000.0, end_ms / 1000.0
        while e - s >= MIN_S:
            stop = min(e, s + WIN_S)
            a, b = int(s * SR), min(int(stop * SR), n_samples)
            if b - a >= int(MIN_S * SR) * 0.9:  # audio may end before the transcript
                out.append((idx, a, b))
            s = stop
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def embed_waveform(wav: np.ndarray, turns: list[tuple[int, int, int]], classifier, *,
                   return_windows: bool = False):
    """Turn vectors from a decoded waveform. Windows of equal length are batched
    (no padding, so a batch gives the same vectors as one-at-a-time).
    return_windows=True returns (turn vectors, {idx: stacked unit window vectors})."""
    import torch

    wins = windows(turns, len(wav))
    by_len: dict[int, list[int]] = defaultdict(list)
    for k, (_i, a, b) in enumerate(wins):
        by_len[b - a].append(k)
    vecs: dict[int, np.ndarray] = {}
    for ks in by_len.values():
        for j in range(0, len(ks), BATCH):
            chunk = ks[j:j + BATCH]
            segs = []
            for k in chunk:
                _i, a, b = wins[k]
                seg = wav[a:b]
                pk = float(np.abs(seg).max())
                segs.append(seg / pk if pk > 0 else seg)
            with torch.inference_mode():
                emb = classifier.encode_batch(torch.from_numpy(np.stack(segs)))
            emb = emb.reshape(len(chunk), -1).float().cpu().numpy()
            for k, v in zip(chunk, emb, strict=True):
                vecs[k] = v
    per_turn: dict[int, list[np.ndarray]] = defaultdict(list)
    for k, (i, _a, _b) in enumerate(wins):
        v = vecs.get(k)
        if v is not None and v.shape[-1] == EMBEDDING_DIM and np.all(np.isfinite(v)):
            per_turn[i].append(_unit(v))
    tv = {i: _unit(np.mean(vs, 0)).astype(np.float32) for i, vs in per_turn.items()}
    if return_windows:
        return tv, {i: np.stack(vs).astype(np.float32) for i, vs in per_turn.items()}
    return tv


def embed_turns(audio_url: str, segments: list[Any], *, tmp_dir: Path | None = None,
                return_windows: bool = False):
    """{segment idx: 192-d unit vector} for every turn >= 1.5 s. Blocking (CPU):
    call via asyncio.to_thread. Returns {} when the encoder is unavailable.
    return_windows=True returns (that, {idx: stacked unit window vectors})."""
    turns = [
        (int(s.idx), int(s.start_ms), int(s.end_ms)) for s in segments
        if int(s.end_ms) - int(s.start_ms) >= MIN_S * 1000
    ]
    empty = ({}, {}) if return_windows else {}
    if not turns:
        return empty
    classifier = _get_classifier()
    if classifier is None:
        return empty
    tmp = tmp_dir or Path(os.environ.get("TMPDIR", "/tmp")) / "media-audio"
    path = _download_audio(audio_url, tmp)
    max_s = max(end_ms for _, _, end_ms in turns) / 1000.0 + 1.0
    fd, raw_name = tempfile.mkstemp(prefix="turn_embed_", suffix=".f32", dir=str(tmp))
    os.close(fd)
    raw_path = Path(raw_name)
    try:
        wav = _decode_memmap(str(path), raw_path, max_seconds=max_s)
        n_samples = len(wav)
        out = embed_waveform(wav, turns, classifier, return_windows=return_windows)
        del wav
    finally:
        raw_path.unlink(missing_ok=True)
    log.info("  speaker_v2: %d/%d turns embedded (%.0f min audio)",
             len(out[0] if return_windows else out), len(turns), n_samples / SR / 60)
    return out
