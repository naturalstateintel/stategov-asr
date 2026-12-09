"""Suite-wide fixtures for the media module tests."""

from __future__ import annotations

import pytest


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
