"""Media API security headers, OpenAPI default-off, and semantic search rate limit tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from legtrack_media import rate_limits
from legtrack_media.config import get_settings
from legtrack_media.main import app, create_app
from legtrack_media.security_headers import CSP

client = TestClient(app)


def _secured(r, *, csp: bool = True) -> None:
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["strict-transport-security"].startswith("max-age=63072000")
    assert r.headers.get("content-security-policy") == (CSP if csp else None)


def test_media_responses_carry_security_headers():
    _secured(client.get("/health"))
    _secured(client.get("/api/modules/media/no-such-route"))
    _secured(
        client.options(
            "/api/modules/media/hearings",
            headers={"Origin": "https://app.stategov.io", "Access-Control-Request-Method": "GET"},
        )
    )


def test_media_openapi_disabled_by_default_and_toggleable(monkeypatch):
    for path in ("/docs", "/redoc", "/openapi.json"):
        r = client.get(path)
        assert r.status_code == 404
        _secured(r, csp=not path.startswith(("/docs", "/redoc")))

    monkeypatch.setattr(get_settings(), "enable_openapi_docs", True)
    docs_client = TestClient(create_app())
    r = docs_client.get("/docs")
    assert r.status_code == 200
    _secured(r, csp=False)


def test_media_semantic_search_uses_rightmost_xff_rate_limit(monkeypatch):
    from legtrack_media.api import semantic

    rate_limits.reset()
    monkeypatch.setattr(semantic, "SEMANTIC_SEARCH_PER_IP", 2)

    async def _fail_embed(_q: str):
        raise semantic.EmbedUnavailableError("offline")

    monkeypatch.setattr(semantic, "embed_query", _fail_embed)
    assert client.get(
        "/api/modules/media/transcripts/search-semantic?q=vouchers",
        headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.88"},
    ).status_code == 503
    assert client.get(
        "/api/modules/media/transcripts/search-semantic?q=vouchers",
        headers={"X-Forwarded-For": "2.2.2.2, 203.0.113.88"},
    ).status_code == 503
    r3 = client.get(
        "/api/modules/media/transcripts/search-semantic?q=vouchers",
        headers={"X-Forwarded-For": "3.3.3.3, 203.0.113.88"},
    )
    assert r3.status_code == 429
