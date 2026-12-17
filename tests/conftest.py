"""Suite-wide fixtures for the media module tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_media_rate_limits():
    from legtrack_media import rate_limits

    rate_limits.reset()
    yield
    rate_limits.reset()


@pytest.fixture(autouse=True)
def _no_hidden_bill_fetch(monkeypatch: pytest.MonkeyPatch):
    """Public reads ask platform-api for operator-hidden bills
    (legtrack_media.hidden_bills). No test may reach the network for it: the
    list is empty unless a test sets one with `hidden_bills._fetch`."""
    from legtrack_media import hidden_bills

    async def _none() -> frozenset:
        return frozenset()

    hidden_bills.reset_cache()
    monkeypatch.setattr(hidden_bills, "_fetch", _none)
    yield
    hidden_bills.reset_cache()


@pytest.fixture(autouse=True)
def _no_recap_notify_post(monkeypatch: pytest.MonkeyPatch):
    """The sweep tells platform-api when it stores a recap
    (legtrack_media.ai_content.recap_notify). No test may reach the network
    for it: the POST is refused unless a test replaces `recap_notify._post`."""
    from legtrack_media.ai_content import recap_notify

    async def _refused(url: str, payload: dict, token: str) -> int:
        raise AssertionError("a test tried to POST a recap to platform-api")

    monkeypatch.setattr(recap_notify, "_post", _refused)
    yield
