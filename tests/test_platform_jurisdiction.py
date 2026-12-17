"""Unit tests for jurisdiction-scoped legislator fetch + cache keying.

Pure functions — no DB, no network. ``platform._fetch_all_legislators`` is
monkeypatched so we exercise the per-jurisdiction cache keying and the
jurisdiction threading without hitting platform-api.
"""

from __future__ import annotations

import pytest

import legtrack_media.platform as platform

AR_ROWS = [
    {"id": "11111111-1111-1111-1111-111111111111", "full_name": "Jonathan Dismang"},
]
MS_ROWS = [
    {"id": "22222222-2222-2222-2222-222222222222", "full_name": "John Horhn"},
]


@pytest.fixture(autouse=True)
def _clear_cache():
    platform._legislators_cache.clear()
    yield
    platform._legislators_cache.clear()


def _install_fake(monkeypatch):
    """Record every jurisdiction the fetch is asked for; return per-state rows."""
    calls: list[str | None] = []

    async def fake_fetch(jurisdiction=None):
        calls.append(jurisdiction)
        if jurisdiction == "AR":
            return list(AR_ROWS)
        if jurisdiction == "MS":
            return list(MS_ROWS)
        return list(AR_ROWS) + list(MS_ROWS)  # un-scoped = every state

    monkeypatch.setattr(platform, "_fetch_all_legislators", fake_fetch)
    return calls


async def test_get_legislators_scopes_by_jurisdiction(monkeypatch):
    _install_fake(monkeypatch)
    ar = await platform.get_legislators("AR")
    ms = await platform.get_legislators("MS")
    assert [r["full_name"] for r in ar] == ["Jonathan Dismang"]
    assert [r["full_name"] for r in ms] == ["John Horhn"]


async def test_get_legislators_none_spans_all_states(monkeypatch):
    _install_fake(monkeypatch)
    everyone = await platform.get_legislators()
    assert {r["full_name"] for r in everyone} == {"Jonathan Dismang", "John Horhn"}


async def test_cache_is_keyed_per_jurisdiction(monkeypatch):
    calls = _install_fake(monkeypatch)
    await platform.get_legislators("AR")
    await platform.get_legislators("AR")  # served from cache — no second fetch
    await platform.get_legislators("MS")  # distinct key -> one more fetch
    assert calls == ["AR", "MS"]


async def test_jurisdiction_key_is_case_insensitive(monkeypatch):
    calls = _install_fake(monkeypatch)
    await platform.get_legislators("ms")
    await platform.get_legislators("MS")  # same normalized key -> cache hit
    assert calls == ["MS"]


async def test_search_is_scoped_to_jurisdiction(monkeypatch):
    _install_fake(monkeypatch)
    # "Dismang" is AR — must NOT surface under an MS-scoped candidate search.
    assert await platform.search_legislators("dismang", jurisdiction="MS") == []
    ar_hits = await platform.search_legislators("dismang", jurisdiction="AR")
    assert [r["full_name"] for r in ar_hits] == ["Jonathan Dismang"]
    ms_hits = await platform.search_legislators("horhn", jurisdiction="MS")
    assert [r["full_name"] for r in ms_hits] == ["John Horhn"]


def _install_http_recorder(monkeypatch):
    """Replace httpx.AsyncClient + settings so _fetch_all_legislators issues a
    recorded GET instead of a real platform-api call. Returns the call log so a
    dropped/renamed jurisdiction query param can't pass silently."""
    calls: list[tuple[str, dict | None]] = []

    class _Resp:
        status_code = 200

        def json(self):
            return []

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, params=None):
            calls.append((url, params))
            return _Resp()

    monkeypatch.setattr(
        platform,
        "get_settings",
        lambda: type("S", (), {"platform_api_base": "http://platform.test"})(),
    )
    monkeypatch.setattr(platform.httpx, "AsyncClient", _Client)
    return calls


async def test_fetch_sends_jurisdiction_query_param(monkeypatch):
    # The one piece of real wiring to platform-api: a scoped fetch must hit
    # /api/legislators with jurisdiction=<state>&limit=500.
    calls = _install_http_recorder(monkeypatch)
    await platform._fetch_all_legislators("MS")
    assert calls[-1][0] == "http://platform.test/api/legislators"
    assert calls[-1][1] == {"limit": 500, "jurisdiction": "MS", "roster": "all"}


async def test_fetch_sends_all_sentinel_when_unscoped(monkeypatch):
    # None (all-states hydration path) must send the explicit 'ALL'
    # sentinel — platform-api now defaults an omitted jurisdiction to AR,
    # which would silently drop MS legislators from id->name hydration.
    calls = _install_http_recorder(monkeypatch)
    await platform._fetch_all_legislators(None)
    assert calls[-1][1] == {"limit": 500, "jurisdiction": "ALL", "roster": "all"}
