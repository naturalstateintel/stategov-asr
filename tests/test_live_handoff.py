"""live_handoff.one: a passed gate writes the live record, anything else sends the hearing to batch."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from legtrack_media import live_handoff as lh

LIVE = {"duration_s": 3600.0, "live_s": 3300.0, "gap_s": 300.0, "probes": 6, "probe_agreement": 0.93,
        "gaps": [[0, 300]], "connections": {"a": {"placed": True}, "b": {"placed": False}}}


def _hearing():
    return SimpleNamespace(id=uuid.uuid4(), date=None, title="House Education", sliq_content_id="34542",
                           audio_url="https://example.invalid/a.mp3")


@pytest.fixture
def calls(monkeypatch):
    seen = {"mark": [], "persist": []}

    async def mark(hid, flag):
        seen["mark"].append((hid, flag))

    async def persist(hid, result, **kw):
        seen["persist"].append((hid, kw))
        return "transcribed"

    monkeypatch.setattr(lh, "mark", mark)
    monkeypatch.setattr(lh, "persist", persist)
    return seen


def _result(passed: bool, reason=None):
    utts = [{"speaker": "A", "start": 0, "end": 1000, "text": "Call to order."}] if passed else []
    return {"duration": 3600, "utterances": utts,
            "meta": {"live": {**LIVE, "gate": {"passed": passed, "reason": reason}}}}


def _remote(result):
    async def run(host, hearing, feed):
        if isinstance(result, Exception):
            raise result
        return result
    return run


async def test_a_passed_gate_writes_the_live_record(monkeypatch, calls):
    h = _hearing()
    monkeypatch.setattr(lh, "remote_live_transcribe", _remote(_result(True)))

    assert await lh.one("local", h, "https://feed.invalid", dry_run=False) == "transcribed"

    [(hid, kw)] = calls["persist"]
    assert hid == h.id and kw["provider"] == "live"
    flag = kw["flags_extra"]["live"]
    assert flag["status"] == "used"
    assert (flag["gap_s"], flag["gaps"], flag["connections"], flag["placed"]) == (300.0, 1, 2, 1)
    assert calls["mark"] == []


async def test_a_rejected_gate_sends_the_hearing_to_batch(monkeypatch, calls):
    h = _hearing()
    monkeypatch.setattr(lh, "remote_live_transcribe", _remote(_result(False, "Live text agreed on 40%.")))

    assert await lh.one("local", h, "https://feed.invalid", dry_run=False) == "rejected"

    [(hid, flag)] = calls["mark"]
    assert hid == h.id and flag["status"] == "rejected" and flag["reason"] == "Live text agreed on 40%."
    assert calls["persist"] == []


async def test_a_failed_run_sends_the_hearing_to_batch(monkeypatch, calls):
    monkeypatch.setattr(lh, "RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(lh, "remote_live_transcribe", _remote(RuntimeError("local command failed (1): curl: (22)")))

    assert await lh.one("local", _hearing(), "https://feed.invalid", dry_run=False) == "failed"

    [(_, flag)] = calls["mark"]
    assert flag["status"] == "rejected" and "curl" in flag["reason"]


async def test_a_dry_run_writes_nothing(monkeypatch, calls, capsys):
    monkeypatch.setattr(lh, "remote_live_transcribe", _remote(_result(False, "no")))
    assert await lh.one("local", _hearing(), "https://feed.invalid", dry_run=True) == "dry_run"
    assert calls == {"mark": [], "persist": []}
    assert '"passed": false' in capsys.readouterr().out


async def test_a_transient_error_retries_once_and_succeeds(monkeypatch, calls):
    h = _hearing()
    attempts = {"n": 0}

    async def flaky(host, hearing, feed):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("curl: (92) HTTP/2 stream 1 was not closed cleanly")
        return _result(True)

    monkeypatch.setattr(lh, "RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(lh, "remote_live_transcribe", flaky)

    assert await lh.one("modal", h, "https://feed.invalid", dry_run=False) == "transcribed"
    assert attempts["n"] == 2
    assert calls["mark"] == []
    assert len(calls["persist"]) == 1
