"""Read-only helper for cross-module platform-api calls.

The module never writes to platform tables (modular contract). The
admin API needs legislator names + roles to hydrate candidates and to
power the override search. Calls to platform-api are batched + cached
in-process — at ~135 legislators, one fetch holds for the TTL window.
"""

from __future__ import annotations

import logging
import time
from uuid import UUID

import httpx

from .config import get_settings

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 300

# Per-id caches are keyed by things that grow without bound (every meeting id,
# every bill id, and committee x date x jurisdiction), so a long-lived process
# would otherwise hold one entry per record it has ever served. Cap them: the
# cache exists to collapse the fan-out inside a single request and the few
# requests behind it, not to be a store.
_CACHE_MAX_ENTRIES = 512


# Generic: the caches hold different value types (list[dict], dict) and dict is
# invariant, so a concrete annotation here would be a type error at every call
# site even though the code is correct.
def _cache_put[V](
    cache: dict[str, tuple[float, V]],
    key: str,
    value: V,
    now: float,
    max_entries: int = _CACHE_MAX_ENTRIES,
) -> None:
    """Insert into a TTL cache, dropping expired rows and holding a size bound.

    Expired entries go first because they are free to lose. If that is not
    enough, the oldest live entries are evicted — a re-fetch is the correct
    cost of a bound, whereas unbounded growth is a leak.
    """
    cache[key] = (now, value)
    if len(cache) <= max_entries:
        return
    for k in [k for k, (ts, _) in cache.items() if now - ts >= _CACHE_TTL_SECONDS]:
        cache.pop(k, None)
    while len(cache) > max_entries:
        oldest = min(cache, key=lambda k: cache[k][0])
        cache.pop(oldest, None)


# Keyed by jurisdiction so an AR-scoped search never serves MS legislators
# (or vice versa). The sentinel "*" key holds the un-scoped, all-states list
# used for id->name hydration, which must span every jurisdiction.
_legislators_cache: dict[str, tuple[float, list[dict]]] = {}
_ALL_JURISDICTIONS = "*"


async def _fetch_all_legislators(jurisdiction: str | None = None) -> list[dict]:
    base = get_settings().platform_api_base.rstrip("/")
    # platform-api defaults an omitted jurisdiction to AR (Phase A unified
    # semantics) — the un-scoped hydration list must span every state, so
    # None maps to the explicit 'ALL' sentinel.
    params: dict[str, object] = {
        "limit": 500,
        "jurisdiction": jurisdiction if jurisdiction else "ALL",
        "roster": "all",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.get(f"{base}/api/legislators", params=params)
    if r.status_code != 200:
        logger.warning("platform /legislators -> %d", r.status_code)
        return []
    return r.json() or []


async def get_legislators(
    jurisdiction: str | None = None, force_refresh: bool = False
) -> list[dict]:
    """Return the cached legislator summary list, refreshing on TTL expiry.

    When ``jurisdiction`` is given (e.g. 'AR', 'MS', case-insensitive) the
    platform-api call is scoped to that state and cached under its own key, so
    the candidate search for an MS hearing never offers AR legislators. ``None``
    fetches every state (used for id->name hydration, which must span states).
    """
    global _legislators_cache
    juris = jurisdiction.upper() if jurisdiction else None
    key = juris or _ALL_JURISDICTIONS
    now = time.monotonic()
    if not force_refresh:
        hit = _legislators_cache.get(key)
        if hit is not None and now - hit[0] < _CACHE_TTL_SECONDS:
            return hit[1]
    data = await _fetch_all_legislators(juris)
    _legislators_cache[key] = (now, data)
    return data


async def get_legislators_by_id() -> dict[str, dict]:
    """Index the legislator list by id (string form for JSONB compatibility).

    Spans every jurisdiction — hydrating an attributed segment's legislator
    name must work regardless of which state's hearing it came from.
    """
    data = await get_legislators()
    return {row["id"]: row for row in data}


_committee_members_cache: dict[str, tuple[float, list[dict]]] = {}


async def get_committee_members(
    committee_id_ext: str,
    as_of: str | None = None,
    jurisdiction: str | None = None,
    session_code: str | None = None,
) -> list[dict]:
    """Roster for a committee via ``/api/committees/{id}/members`` (cached).

    Used by the entity-correction pass to narrow the legislator candidate set to a
    hearing's committee, and by hearing-level attribution to find the chair.
    Degrades gracefully to ``[]`` on any failure / no roster — the caller then
    falls back to the full legislator list, or omits the derived fact.

    ``as_of`` (ISO ``YYYY-MM-DD``) asks for the roster of the session in force on
    that date; platform 404s when nothing, or more than one thing, is in force.
    That 404 is the correct answer and must not be retried unscoped — "the newest
    roster row" is exactly the fabrication the date scoping exists to prevent.

    ``session_code`` asks for one named session's roster instead (the v2 interim
    roster reads ArkLeg's current session this way).

    Committee rows are per session, so the cache key covers every input; a
    same-id lookup for a different date is a different roster, not a cache hit.
    """
    if not committee_id_ext:
        return []
    juris = jurisdiction.upper() if jurisdiction else None
    key = f"{committee_id_ext}|{as_of or ''}|{juris or ''}|{session_code or ''}"
    now = time.monotonic()
    hit = _committee_members_cache.get(key)
    if hit is not None and now - hit[0] < _CACHE_TTL_SECONDS:
        return hit[1]
    base = get_settings().platform_api_base.rstrip("/")
    params: dict[str, object] = {}
    if as_of:
        params["as_of"] = as_of
    if session_code:
        params["session_code"] = session_code
    if juris:
        params["jurisdiction"] = juris
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                f"{base}/api/committees/{committee_id_ext}/members", params=params
            )
    except httpx.HTTPError as exc:
        logger.warning("platform committee members %r: %s", committee_id_ext, exc)
        return []
    if r.status_code != 200:
        logger.warning("platform committee members %r -> %d", committee_id_ext, r.status_code)
        return []
    # The endpoint returns an envelope ({committee_id, committee_name, session_*,
    # members}); every caller here wants the member rows. Reading the envelope as
    # a list silently iterated its KEYS, so the roster was unusable.
    try:
        data = (r.json() or {}).get("members") or []
    except (AttributeError, ValueError) as exc:
        logger.warning("platform committee members %r: bad response %s", committee_id_ext, exc)
        return []
    _cache_put(_committee_members_cache, key, data, now)
    return data


_hearing_detail_cache: dict[str, tuple[float, dict]] = {}
_bill_cache: dict[str, tuple[float, dict]] = {}


async def get_hearing_detail(meeting_id: str) -> dict | None:
    """Platform meeting detail via ``/api/hearings/{id}`` (TTL-cached per id).

    Read for its ``agenda`` — the scheduled bills for a meeting. Returns None on
    any failure or 404; the caller then reports the agenda as UNKNOWN (a null
    ``agenda``), not as empty. An empty list would assert a count we never read,
    which is the one thing this path must never do.
    """
    if not meeting_id:
        return None
    key = str(meeting_id)
    now = time.monotonic()
    hit = _hearing_detail_cache.get(key)
    if hit is not None and now - hit[0] < _CACHE_TTL_SECONDS:
        return hit[1]
    base = get_settings().platform_api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{base}/api/hearings/{key}")
    except httpx.HTTPError as exc:
        logger.warning("platform hearing detail %r: %s", key, exc)
        return None
    if r.status_code != 200:
        logger.warning("platform hearing detail %r -> %d", key, r.status_code)
        return None
    try:
        data = r.json()
    except ValueError as exc:
        logger.warning("platform hearing detail %r: bad response %s", key, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("platform hearing detail %r: unexpected payload shape", key)
        return None
    _cache_put(_hearing_detail_cache, key, data, now)
    return data


async def get_bill(bill_id: str) -> dict | None:
    """Bill detail via ``/api/bills/{id}`` (TTL-cached per id).

    Read for its ``sponsors`` rows. ``bill_id`` should be the platform UUID that
    the agenda item carries — the measure-number path would need a session and a
    jurisdiction to be unambiguous. Returns None on any failure or 404.
    """
    if not bill_id:
        return None
    key = str(bill_id)
    now = time.monotonic()
    hit = _bill_cache.get(key)
    if hit is not None and now - hit[0] < _CACHE_TTL_SECONDS:
        return hit[1]
    base = get_settings().platform_api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{base}/api/bills/{key}")
    except httpx.HTTPError as exc:
        logger.warning("platform bill %r: %s", key, exc)
        return None
    if r.status_code != 200:
        logger.warning("platform bill %r -> %d", key, r.status_code)
        return None
    try:
        data = r.json()
    except ValueError as exc:
        logger.warning("platform bill %r: bad response %s", key, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("platform bill %r: unexpected payload shape", key)
        return None
    _cache_put(_bill_cache, key, data, now)
    return data


def role_label(chamber: str | None) -> str:
    if chamber == "senate":
        return "Senator"
    if chamber == "house":
        return "Representative"
    return "Legislator"


# Current-biennium photo directory on arkleg. Member portraits live at
# /Content/photos/{biennium}/{House|Senate}/{arkleg_member_id}_lg.jpg — verified
# 2026-06-08. Bump on a new biennium (the old dir keeps serving prior members).
ARKLEG_PHOTO_BIENNIUM = "2025"


def arkleg_photo_url(arkleg_member_id: str | None, chamber: str | None) -> str | None:
    """Deterministic arkleg portrait URL for a legislator, or None when we can't
    build one (external speaker, missing member id, or unknown chamber). The
    image may still 404 for a member without a photo — the client hides on error.
    """
    if not arkleg_member_id:
        return None
    c = (chamber or "").strip().lower()
    if c in ("h", "house"):
        ch = "House"
    elif c in ("s", "senate"):
        ch = "Senate"
    else:
        return None
    return (
        f"https://arkleg.state.ar.us/Content/photos/{ARKLEG_PHOTO_BIENNIUM}"
        f"/{ch}/{arkleg_member_id}_lg.jpg"
    )


def affiliation_label(party: str | None, chamber: str | None) -> str | None:
    parts = [p for p in (party, role_label(chamber) if chamber else None) if p]
    return " · ".join(parts) if parts else None


async def search_legislators(
    q: str, limit: int = 20, jurisdiction: str | None = None
) -> list[dict]:
    """Substring search — done in-process against the cache to avoid hitting
    platform-api on every keystroke. Pass ``jurisdiction`` to scope candidates
    to one state's roster (the hearing's jurisdiction); ``None`` spans states."""
    if not q or len(q) < 2:
        return []
    needle = q.lower()
    data = await get_legislators(jurisdiction)
    out: list[dict] = []
    for row in data:
        full_name = (row.get("full_name") or "").lower()
        if needle in full_name:
            out.append(row)
            if len(out) >= limit:
                break
    return out


def _safe_uuid(s: str | None) -> UUID | None:
    if not s:
        return None
    try:
        return UUID(s)
    except (ValueError, TypeError):
        return None


async def resolve_scheduled_meeting_by_slug(slug: str) -> UUID | None:
    """Look up the platform `scheduled_meetings.id` for a hearing slug.

    Returns the UUID if platform has a match, None otherwise. Network
    failures and 5xx are logged and treated as "no match" — the caller
    persists the slug regardless so the unlinked state is visible (per
    docs/media-platform-join-design.md "null when uncertain" rule).
    """
    base = get_settings().platform_api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{base}/api/hearings/by-slug/{slug}")
    except httpx.HTTPError as exc:
        logger.warning("platform by-slug %r: %s", slug, exc)
        return None
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        logger.warning("platform by-slug %r -> %d", slug, r.status_code)
        return None
    try:
        return UUID(r.json()["id"])
    except (KeyError, ValueError, TypeError) as exc:
        logger.warning("platform by-slug %r: bad response %s", slug, exc)
        return None


async def get_context_keyterms(meeting_id: object) -> list[str]:
    """Ordered ASR hints. An absent or unusable pack falls back to the roster."""
    from .transcription import MAX_CONTEXT_KEYTERMS, normalize_keyterms

    if not meeting_id:
        return []
    base = get_settings().platform_api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{base}/api/hearings/{meeting_id}/context-pack")
            if response.status_code != 200:
                return []
            pack = response.json()
    except (httpx.HTTPError, ValueError):
        return []
    terms = pack.get("keyterms") if isinstance(pack, dict) else None
    if not isinstance(terms, list):
        return []
    return normalize_keyterms(terms, limit=MAX_CONTEXT_KEYTERMS)


async def upsert_hearing_people(
    hearing: object,
    intros: dict[int, dict],
    *,
    source: str = "speaker_v2_live",
) -> dict:
    """Push self-identified hearing witnesses to platform-api People DB (best-effort).

    Public scope only. Uses the exact HearingUpsertIn payload contract validated
    against platform-api. Skips cleanly when PLATFORM_SERVICE_TOKEN is unset or
    no witnesses were extracted; never raises on HTTP errors.
    """
    from .ai_content.recap_notify import is_safe_endpoint

    if not intros:
        return {"status": "skipped", "reason": "no_intros", "witnesses": 0}
    settings = get_settings()
    token = (settings.platform_service_token or "").strip()
    if not token:
        return {"status": "skipped", "reason": "no_token", "witnesses": 0}
    url = f"{settings.platform_api_base.rstrip('/')}/api/internal/people/upsert-from-hearing"
    if not is_safe_endpoint(url):
        return {"status": "skipped", "reason": "unsafe_endpoint", "witnesses": 0}

    seen: set[tuple[str, str, str]] = set()
    witnesses: list[dict] = []
    for seg_idx in sorted(intros):
        rec = intros[seg_idx]
        stated_name = (rec.get("stated_name") or "").strip()
        if not stated_name:
            continue
        stated_org = (rec.get("stated_org") or "").strip() or None
        stated_title = (rec.get("stated_title") or "").strip() or None
        key = (stated_name.casefold(), (stated_org or "").casefold(), (stated_title or "").casefold())
        if key in seen:
            continue
        seen.add(key)
        witnesses.append({
            "stated_name": stated_name,
            "stated_org": stated_org,
            "stated_title": stated_title,
            "first_seg_idx": int(rec.get("segment_idx", seg_idx)),
            "start_ms": rec.get("start_ms"),
            "attribution_status": "self_identified",
            "receipts": [{
                "kind": "self_intro",
                "segment_idx": int(rec.get("segment_idx", seg_idx)),
                "start_ms": rec.get("start_ms"),
                "quote": rec.get("quote") or "",
            }],
        })
    if not witnesses:
        return {"status": "skipped", "reason": "no_witnesses", "witnesses": 0}

    meeting_id = getattr(hearing, "platform_scheduled_meeting_id", None)
    jurisdiction = (getattr(hearing, "jurisdiction", None) or "AR").strip() or "AR"
    payload = {
        "hearing_id": str(hearing.id),
        "scheduled_meeting_id": str(meeting_id) if meeting_id else None,
        "jurisdiction": jurisdiction,
        "source": source,
        "witnesses": witnesses,
    }
    try:
        async with httpx.AsyncClient(
            headers={"x-stategov-service-token": token}, timeout=15.0
        ) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code != 200:
                logger.warning("people_db upsert HTTP %d for hearing %s", resp.status_code, payload["hearing_id"])
                return {"status": "error", "http_status": resp.status_code, "witnesses": len(witnesses)}
            body = resp.json() if resp.content else {}
            return {
                "status": "ok",
                "witnesses": len(witnesses),
                "people_created": body.get("people_created"),
                "appearances_created": body.get("appearances_created"),
            }
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("people_db upsert failed for hearing %s: %s", payload["hearing_id"], exc)
        return {"status": "error", "error": type(exc).__name__, "witnesses": len(witnesses)}
