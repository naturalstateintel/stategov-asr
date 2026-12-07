"""Reader auth: the Clerk issuer allowlist and the firm check (no network)."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

from legtrack_media import auth

PRIMARY = "https://primary.clerk.accounts.dev"
EXTRA = "https://clerk.example.org"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _settings(**kw):
    base = dict(clerk_issuer=PRIMARY + "/", clerk_extra_issuers=f" {EXTRA}, {PRIMARY} ,",
                entitlements_api_url="", entitlements_service_token="")
    return SimpleNamespace(**{**base, **kw})


def _token(iss, **claims):
    return jwt.encode({"iss": iss, "sub": "user_1", "exp": int(time.time()) + 60, **claims}, KEY, algorithm="RS256")


@pytest.fixture
def jwks(monkeypatch):
    fetched = []

    def client(issuer):
        fetched.append(issuer)
        return SimpleNamespace(get_signing_key_from_jwt=lambda _t: SimpleNamespace(key=KEY.public_key()))

    monkeypatch.setattr(auth, "get_settings", lambda: _settings())
    monkeypatch.setattr(auth, "_jwks_client", client)
    return fetched


def test_allowed_issuers_dedupes_and_keeps_the_primary_first(jwks):
    assert auth.allowed_issuers() == [PRIMARY, EXTRA]


def test_each_allowlisted_issuer_verifies_against_its_own_keys(jwks):
    assert auth._verify_claims(_token(EXTRA), auth.allowed_issuers())["sub"] == "user_1"
    assert jwks == [EXTRA]


def test_any_other_issuer_is_refused_before_a_key_fetch(jwks):
    with pytest.raises(HTTPException) as e:
        auth._verify_claims(_token("https://evil.example"), auth.allowed_issuers())
    assert e.value.status_code == 401 and jwks == []


def test_admin_path_takes_the_primary_issuer_only(jwks):
    with pytest.raises(HTTPException):
        auth._verify_token(_token(EXTRA))
    assert auth._verify_token(_token(PRIMARY)) == "user_1"


def test_firm_reader_records_issuer_user_and_org(jwks, monkeypatch):
    seen = []

    async def firm(instance, org):
        seen.append((instance, org))
        return org == "org_firmfirmfirm1"

    monkeypatch.setattr(auth, "_org_is_firm", firm)
    r = asyncio.run(auth.require_firm_reader(f"Bearer {_token(EXTRA, o={'id': 'org_firmfirmfirm1'})}"))
    assert (r.issuer, r.user_id, r.org_id) == (EXTRA, "user_1", "org_firmfirmfirm1")
    assert seen == [("clerk.example.org", "org_firmfirmfirm1")]
    with pytest.raises(HTTPException) as e:
        asyncio.run(auth.require_firm_reader(f"Bearer {_token(EXTRA, org_id='org_notafirm00001')}"))
    assert e.value.status_code == 403
    with pytest.raises(HTTPException) as e:  # signed in with no org
        asyncio.run(auth.require_firm_reader(f"Bearer {_token(EXTRA)}"))
    assert e.value.status_code == 403
    with pytest.raises(HTTPException) as e:
        asyncio.run(auth.require_firm_reader(None))
    assert e.value.status_code == 401


def test_the_firm_check_fails_closed(monkeypatch):
    auth._FIRM_CACHE.clear()
    monkeypatch.setattr(auth, "get_settings", lambda: _settings())
    with pytest.raises(HTTPException) as e:
        asyncio.run(auth._org_is_firm("x", "org_aaaaaaaaaa"))
    assert e.value.status_code == 503  # not configured
    monkeypatch.setattr(auth, "get_settings", lambda: _settings(
        entitlements_api_url="http://127.0.0.1:9", entitlements_service_token="t" * 32))
    with pytest.raises(HTTPException) as e:
        asyncio.run(auth._org_is_firm("x", "org_aaaaaaaaaa"))
    assert e.value.status_code == 503  # unreachable, no earlier answer
    auth._FIRM_CACHE[("x", "org_aaaaaaaaaa")] = (True, time.monotonic() - 3600)
    assert asyncio.run(auth._org_is_firm("x", "org_aaaaaaaaaa")) is True  # the last answer stands
    auth._FIRM_CACHE.clear()
