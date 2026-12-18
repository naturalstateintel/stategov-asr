"""Speaker-ID v2 per-turn embedding recipe, with a fake encoder (no model)."""
from __future__ import annotations

import numpy as np
import torch

from legtrack_media.speakers.v2.turn_embed import SR, embed_waveform, windows


class FakeEncoder:
    """Deterministic 192-d vector from window content; records batch shapes."""

    def __init__(self):
        self.batches = []
        self.proj = torch.from_numpy(np.random.default_rng(0).standard_normal((64, 192)).astype(np.float32))

    def encode_batch(self, x):
        self.batches.append(tuple(x.shape))
        assert float(x.abs().max()) <= 1.0 + 1e-6  # peak-normalised
        feats = torch.stack([torch.histc(r, bins=64, min=-1, max=1) / r.numel() for r in x])
        return (feats @ self.proj).unsqueeze(1)


def test_windows_follow_the_recipe():
    turns = [(0, 0, 20_000), (1, 30_000, 39_000), (2, 50_000, 51_200)]
    w = windows(turns, 60 * SR)
    by = {}
    for i, a, b in w:
        by.setdefault(i, []).append((b - a) / SR)
    assert by[0] == [8.0, 8.0, 4.0]
    assert by[1] == [8.0]  # trailing 1 s dropped
    assert 2 not in by     # under 1.5 s: no window, never named


def test_batched_vectors_match_one_at_a_time():
    rng = np.random.default_rng(1)
    wav = (rng.standard_normal(70 * SR) * 0.1).astype(np.float32)
    turns = [(0, 0, 20_000), (1, 22_000, 40_000), (2, 41_000, 44_000), (3, 50_000, 51_000)]
    enc = FakeEncoder()
    batched = embed_waveform(wav, turns, enc)
    assert any(b[0] > 1 for b in enc.batches)
    single = {}
    for t in turns:
        single.update(embed_waveform(wav, [t], FakeEncoder()))
    assert set(batched) == {0, 1, 2}
    for i in batched:
        assert np.allclose(batched[i], single[i], atol=1e-5)
        assert abs(float(np.linalg.norm(batched[i])) - 1) < 1e-5
    tv, wins = embed_waveform(wav, turns, FakeEncoder(), return_windows=True)
    assert {i: len(w) for i, w in wins.items()} == {0: 3, 1: 3, 2: 1}
    for i, w in wins.items():
        assert np.allclose(np.linalg.norm(w, axis=1), 1, atol=1e-5)  # unit windows
        m = w.mean(0)
        assert np.allclose(tv[i], m / np.linalg.norm(m), atol=1e-5)  # turn = unit mean of windows


def test_decode_memmap_caps_duration_and_cleans_temp_file(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from legtrack_media.speakers.v2 import turn_embed

    captured_cmd = []
    wav_data = np.linspace(-0.5, 0.5, 10 * SR, dtype=np.float32)

    def fake_run(cmd, **kw):
        captured_cmd.extend(cmd)
        out_path = cmd[-1]
        with open(out_path, "wb") as fp:
            fp.write(wav_data.tobytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(turn_embed.subprocess, "run", fake_run)
    monkeypatch.setattr(turn_embed, "_get_classifier", lambda: FakeEncoder())
    monkeypatch.setattr(turn_embed, "_download_audio", lambda url, d: d / "audio.mp3")

    segs = [SimpleNamespace(idx=0, start_ms=0, end_ms=9_000)]
    out = turn_embed.embed_turns("https://example.invalid/a.mp3", segs, tmp_dir=tmp_path)
    assert 0 in out
    assert "-t" in captured_cmd
    t_val = float(captured_cmd[captured_cmd.index("-t") + 1])
    assert t_val == 10.0
    assert list(tmp_path.glob("turn_embed_*.f32")) == []
