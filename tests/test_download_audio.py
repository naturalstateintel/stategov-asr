"""Audio download for speaker embedding: a dropped connection resumes from the
bytes on disk, and a trickling download stops at the deadline. Pure (no network)."""

from __future__ import annotations

from contextlib import contextmanager

import httpx
import pytest

import legtrack_media.speakers.embeddings as emb

DATA = bytes(range(256)) * 40  # 10 KB


class FakeResp:
    def __init__(self, status, body, fail_after=None):
        self.status_code, self.body, self.fail_after = status, body, fail_after

    def raise_for_status(self):
        pass

    def iter_bytes(self, chunk_size):
        sent = 0
        for i in range(0, len(self.body), 1024):
            if self.fail_after is not None and sent >= self.fail_after:
                raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
            yield self.body[i:i + 1024]
            sent += 1024


def fake_stream(responses, calls):
    @contextmanager
    def stream(method, url, timeout=None, headers=None):
        calls.append(headers)
        yield responses.pop(0)(headers)
    return stream


def test_dropped_connection_resumes_with_range(tmp_path, monkeypatch):
    calls = []

    def first(_h):
        return FakeResp(200, DATA, fail_after=3072)

    def second(h):
        start = int(h["Range"].split("=")[1].rstrip("-"))
        return FakeResp(206, DATA[start:])

    monkeypatch.setattr(emb.httpx, "stream", fake_stream([first, second], calls))
    path = emb._download_audio("https://cdn.example/a.mp3", tmp_path)
    assert path.read_bytes() == DATA
    assert calls == [None, {"Range": "bytes=3072-"}]
    assert not (tmp_path / "a.mp3.part").exists()


def test_range_ignored_starts_over(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(emb.httpx, "stream", fake_stream(
        [lambda h: FakeResp(200, DATA, fail_after=2048), lambda h: FakeResp(200, DATA)], calls))
    assert emb._download_audio("https://cdn.example/b.mp3", tmp_path).read_bytes() == DATA


def test_gives_up_after_the_last_try_and_leaves_no_file(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(emb.httpx, "stream", fake_stream(
        [lambda h: FakeResp(200, DATA, fail_after=1024)] * emb.DOWNLOAD_TRIES, calls))
    with pytest.raises(httpx.RemoteProtocolError):
        emb._download_audio("https://cdn.example/c.mp3", tmp_path)
    assert len(calls) == emb.DOWNLOAD_TRIES
    assert list(tmp_path.iterdir()) == []


def test_trickling_download_stops_at_the_deadline(tmp_path, monkeypatch):
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(emb.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(emb, "DOWNLOAD_DEADLINE_S", 250)
    monkeypatch.setattr(emb.httpx, "stream", fake_stream([lambda h: FakeResp(200, DATA)], []))
    with pytest.raises(TimeoutError):
        emb._download_audio("https://cdn.example/d.mp3", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_stale_part_file_is_not_resumed(tmp_path, monkeypatch):
    (tmp_path / "e.mp3.part").write_bytes(b"old bytes from a killed process")
    calls = []
    monkeypatch.setattr(emb.httpx, "stream", fake_stream([lambda h: FakeResp(200, DATA)], calls))
    assert emb._download_audio("https://cdn.example/e.mp3", tmp_path).read_bytes() == DATA
    assert calls == [None]
