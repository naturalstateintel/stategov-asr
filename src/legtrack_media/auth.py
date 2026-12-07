"""Auth shims — service token for internal/VPS calls, Clerk JWT for admin.

Mirrors `apps/platform-api`'s JWT verification but without persisting users —
the module never owns a users table (module isolation rule). Email lookup
against Clerk's backend API is cached in-process so admin requests don't
each pay a round trip.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

import httpx
import jwt
from fastapi import Header, HTTPException, Request, status
from jwt import PyJWKClient

from .config import get_settings

logger = logging.getLogger(__name__)

# Default fallback when no ADMIN_EMAILS_CSV is set in env. The hardcoded
# entry exists so a misconfigured deploy still gates the API; collaborators
# get added via env var, not code change.
DEFAULT_ADMIN_EMAILS = {"admin@example.org"}
DEFAULT_LOCAL_ADMIN_EMAIL = "admin@example.org"


def _admin_emails() -> set[str]:
    """Env-driven allowlist. Falls back to DEFAULT_ADMIN_EMAILS when empty."""
    raw = get_settings().admin_emails_csv.strip()
    if not raw:
        return DEFAULT_ADMIN_EMAILS
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def _admin_api_tokens() -> dict[str, str]:
    """Multi-admin token map: {token: email}. Empty when not configured.

    Parsed from JSON env. Malformed payloads log + return {} so the
    deploy still serves Clerk-gated traffic — a typo here doesn't take
    the whole admin surface down.
    """
    raw = get_settings().admin_api_tokens_json.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("ADMIN_API_TOKENS_JSON parse failed: %s", e)
        return {}
    if not isinstance(parsed, dict):
        logger.error("ADMIN_API_TOKENS_JSON must be an object {token: email}")
        return {}
    return {str(k): str(v).lower() for k, v in parsed.items()}


# Module-level export kept for backwards compat — code that imported
# ADMIN_EMAILS as a constant still works, but the runtime allowlist
# comes from `_admin_emails()` (env-driven).
ADMIN_EMAILS = DEFAULT_ADMIN_EMAILS

# In-process email cache: clerk_user_id -> (email, fetched_at_epoch)
_EMAIL_CACHE: dict[str, tuple[str | None, float]] = {}
_EMAIL_CACHE_TTL_SECONDS = 300


def require_internal_token(request: Request) -> None:
    """Service-token guard for /internal/* endpoints used by the VPS."""
    settings = get_settings()
    expected = settings.media_api_internal_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Internal token not configured on the server",
        )
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
    token = auth[len("bearer ") :].strip()
    if token != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)


def allowed_issuers() -> list[str]:
    """Every Clerk issuer whose session tokens the reader routes accept, primary
    first (platform-api's auth.allowed_issuers, same settings)."""
    settings = get_settings()
    out: list[str] = []
    for raw in [settings.clerk_issuer, *settings.clerk_extra_issuers.split(",")]:
        iss = raw.strip().rstrip("/")
        if iss and iss not in out:
            out.append(iss)
    return out


@lru_cache
def _jwks_client(issuer: str) -> PyJWKClient:
    """One PyJWKClient per issuer per process."""
    return PyJWKClient(f"{issuer}/.well-known/jwks.json")


def _verify_claims(token: str, issuers: list[str]) -> dict:
    """Verify a Clerk session JWT against one of ``issuers`` and return its
    claims. The issuer is read unverified only to pick which allowlisted JWKS
    to check; a token naming any other issuer is refused before a network call."""
    if not issuers:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication not configured",
        )
    try:
        unverified = jwt.decode(token, options={"verify_signature": False})
    except jwt.InvalidTokenError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {e}"
        ) from e
    iss = str(unverified.get("iss") or "").rstrip("/")
    if iss not in issuers:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token: issuer"
        )
    try:
        signing_key = _jwks_client(iss).get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            issuer=iss,
            options={"verify_aud": False},
        )
    except jwt.ExpiredSignatureError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired"
        ) from e
    except jwt.InvalidTokenError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid token: {e}"
        ) from e

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Token missing sub claim"
        )
    return payload


def _verify_token(token: str) -> str:
    """Admin path: the primary issuer only (its backend API resolves the email)."""
    issuer = get_settings().clerk_issuer.strip().rstrip("/")
    return _verify_claims(token, [issuer] if issuer else [])["sub"]


async def _fetch_clerk_email(clerk_user_id: str) -> str | None:
    settings = get_settings()
    if not settings.clerk_secret_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(
                f"{settings.clerk_api_url}/v1/users/{clerk_user_id}",
                headers={"Authorization": f"Bearer {settings.clerk_secret_key}"},
            )
        if r.status_code != 200:
            logger.warning(
                "clerk user lookup %s -> %d", clerk_user_id, r.status_code
            )
            return None
        body = r.json()
        primary_id = body.get("primary_email_address_id")
        for e in body.get("email_addresses") or []:
            if e.get("id") == primary_id:
                return e.get("email_address")
        emails = body.get("email_addresses") or []
        return emails[0].get("email_address") if emails else None
    except Exception:
        logger.exception("clerk email lookup failed for %s", clerk_user_id)
        return None


async def _resolve_email(clerk_user_id: str) -> str | None:
    now = time.monotonic()
    cached = _EMAIL_CACHE.get(clerk_user_id)
    if cached is not None and now - cached[1] < _EMAIL_CACHE_TTL_SECONDS:
        return cached[0]
    email = await _fetch_clerk_email(clerk_user_id)
    _EMAIL_CACHE[clerk_user_id] = (email, now)
    return email


async def require_admin(
    authorization: Annotated[str | None, Header()] = None,
    x_local_admin_token: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
) -> str:
    """Admin gate. Three accepted auth paths:

    1. `X-Local-Admin-Token` matching `LOCAL_ADMIN_TOKEN` env, only when
       NOT running on Railway. Local dev path; refused on prod.
    2. `X-Admin-Token` matching a key in `ADMIN_API_TOKENS_JSON` whose
       mapped email is in the ADMIN_EMAILS allowlist. Multi-admin path,
       valid on prod — same risk profile as a long-lived Clerk JWT.
    3. Clerk JWT in `Authorization: Bearer`, primary path for the
       Vercel dark UI.

    The matched email becomes the audit identity (`acted_by`).
    """
    settings = get_settings()
    allowed = _admin_emails()

    # Path 1: local-only bypass (dev/laptop)
    if (
        x_local_admin_token
        and settings.local_admin_token
        and not os.environ.get("RAILWAY_ENVIRONMENT_NAME")
        and x_local_admin_token == settings.local_admin_token
    ):
        logger.info(
            "require_admin: local-token bypass accepted (no Clerk verification)"
        )
        return DEFAULT_LOCAL_ADMIN_EMAIL

    # Path 2: multi-admin token (prod and non-prod)
    if x_admin_token:
        tokens = _admin_api_tokens()
        email = tokens.get(x_admin_token)
        if email and email in allowed:
            logger.info(
                "require_admin: admin-token accepted for %s", email
            )
            return email
        if email:
            # Token recognized but the mapped email isn't (currently) an admin.
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Token recognized but email is not on the admin allowlist",
            )
        # Otherwise unknown token — fall through to Clerk so a stale
        # X-Admin-Token header doesn't lock out a valid Clerk session.

    # Path 3: Clerk JWT
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing admin credentials",
        )
    clerk_user_id = _verify_token(authorization[7:].strip())
    email = await _resolve_email(clerk_user_id)
    if email is None or email.lower() not in allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return email


async def require_user(
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """Any signed-in reader from an allowlisted Clerk issuer. Returns the
    Clerk user id. Grants nothing beyond what the calling route allows."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required"
        )
    return _verify_claims(authorization[7:].strip(), allowed_issuers())["sub"]


@dataclass(frozen=True)
class FirmReader:
    """A signed-in reader whose active Clerk org holds firm access (D20)."""

    issuer: str
    user_id: str
    org_id: str


FIRM_PRODUCT = "firm"
_ORG_ID_RE = re.compile(r"^org_[A-Za-z0-9]{10,60}$")
_FIRM_TTL_SECONDS = 60
# (issuer host, org id) -> (holds firm access, answered at)
_FIRM_CACHE: dict[tuple[str, str], tuple[bool, float]] = {}


async def _org_is_firm(instance: str, org_id: str) -> bool:
    """Ask the entitlements service whether this org, under this Clerk
    instance, holds firm access. Cached 60s; when the service cannot answer,
    its last answer stands. With no answer at all the request is refused (503),
    never let through."""
    settings = get_settings()
    base = settings.entitlements_api_url.strip().rstrip("/")
    token = settings.entitlements_service_token.strip()
    if not base or not token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Firm check not configured"
        )
    key = (instance, org_id)
    now = time.monotonic()
    hit = _FIRM_CACHE.get(key)
    if hit is not None and now - hit[1] < _FIRM_TTL_SECONDS:
        return hit[0]
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(
                f"{base}/v1/orgs/{org_id}/entitlements",
                params={"instance": instance},
                headers={"Authorization": f"Bearer {token}"},
            )
        r.raise_for_status()
        products = r.json().get("products")
        if not isinstance(products, list):
            raise ValueError("bad body")
    except Exception as e:  # any failure falls back the same way
        logger.warning("entitlements unavailable (%s)", type(e).__name__)
        if hit is not None:
            return hit[0]
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="try_again"
        ) from e
    firm = FIRM_PRODUCT in products
    _FIRM_CACHE[key] = (firm, now)
    return firm


async def require_firm_reader(
    authorization: Annotated[str | None, Header()] = None,
) -> FirmReader:
    """A signed-in reader (any allowlisted Clerk issuer) whose active org holds
    firm access. 401 when not signed in, 403 when not a firm."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required"
        )
    claims = _verify_claims(authorization[7:].strip(), allowed_issuers())
    o = claims.get("o")
    org = claims.get("org_id") or (o.get("id") if isinstance(o, dict) else None)  # Clerk v1 / v2 claims
    if not isinstance(org, str) or not _ORG_ID_RE.match(org):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="firm_required")
    issuer = str(claims["iss"]).rstrip("/")
    if not await _org_is_firm(issuer.split("://", 1)[-1], org):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="firm_required")
    return FirmReader(issuer=issuer, user_id=claims["sub"], org_id=org)


__all__ = [
    "ADMIN_EMAILS",
    "FirmReader",
    "allowed_issuers",
    "require_admin",
    "require_firm_reader",
    "require_internal_token",
    "require_user",
]
