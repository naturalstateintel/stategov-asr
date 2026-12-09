"""Operator-hidden bills (platform `hide_bill`) on media surfaces.

An operator hides a bill on platform-api (a test bill such as SB1). Every
platform list leaves it out, and `GET /api/bills/hidden` names each one as
'<session>:<bill>' ("2027R:SB1"). This module reads that list (cached for a
minute) so media's moments and chapters drop the same bills.

Media rows name a bill by measure number only ("SB1"), with no session. A
hidden bill is matched in hearings dated in its session's year or the year
before it (prefiled bills are heard in the interim before a regular session).
A leak costs more than a gap, so a hearing with no date is treated as a match.

Fails open with the last list it read: a platform outage never takes the
moments feed down, and a bill hidden before the outage stays hidden.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import date

import httpx
from sqlalchemy import and_, false, func, not_, or_, true
from sqlalchemy.sql.elements import ColumnElement

from .config import get_settings

logger = logging.getLogger(__name__)

TTL_SECONDS = 60.0
# After a failed read, wait this long before trying again (keeps a platform
# outage from adding a timeout to every request).
RETRY_SECONDS = 30.0
TIMEOUT_SECONDS = 3.0

_REF_RE = re.compile(r"^(\d{4})[A-Z0-9]{0,4}:([A-Z]{1,4}\d{1,6})$")


@dataclass(frozen=True)
class HiddenBill:
    measure: str  # "SB1"
    year: int | None  # the session's year, 2027 for "2027R"

    def covers(self, on: date | None) -> bool:
        return self.year is None or on is None or on.year in (self.year - 1, self.year)


_state: dict[str, object] = {"at": 0.0, "bills": frozenset(), "ok": False}


def normalize(bill: str | None) -> str:
    return re.sub(r"\s+", "", bill or "").upper()


def parse_refs(refs: list[str]) -> frozenset[HiddenBill]:
    out: set[HiddenBill] = set()
    for ref in refs:
        if not isinstance(ref, str):
            continue
        raw = ref.strip().upper()
        if raw.startswith("BILL:"):
            raw = raw[5:]
        m = _REF_RE.match(raw)
        if m:
            out.add(HiddenBill(m.group(2), int(m.group(1))))
    return frozenset(out)


async def _fetch() -> frozenset[HiddenBill] | None:
    base = get_settings().platform_api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            r = await client.get(f"{base}/api/bills/hidden")
        if r.status_code != 200:
            logger.warning("hidden_bills: platform /bills/hidden -> %d", r.status_code)
            return None
        return parse_refs((r.json() or {}).get("refs") or [])
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("hidden_bills: platform /bills/hidden failed: %s", exc)
        return None


async def hidden_bills() -> frozenset[HiddenBill]:
    """Every hidden bill, read at most once a minute; the last good list on error."""
    now = time.monotonic()
    age = now - float(_state["at"])  # type: ignore[arg-type]
    if age < (TTL_SECONDS if _state["ok"] else RETRY_SECONDS) and _state["at"]:
        return _state["bills"]  # type: ignore[return-value]
    fresh = await _fetch()
    _state["at"] = now
    _state["ok"] = fresh is not None
    if fresh is not None:
        _state["bills"] = fresh
    return _state["bills"]  # type: ignore[return-value]


def reset_cache() -> None:
    _state.update(at=0.0, bills=frozenset(), ok=False)


def is_hidden(bill: str | None, on: date | None, hidden: frozenset[HiddenBill]) -> bool:
    if not bill or not hidden:
        return False
    measure = normalize(bill)
    return any(h.measure == measure and h.covers(on) for h in hidden)


def visible_clause(bill_column, date_column, hidden: frozenset[HiddenBill]) -> ColumnElement[bool]:
    """SQL twin of `is_hidden`, negated: true for a row whose bill is not hidden."""
    if not hidden:
        return true()
    matches = []
    for h in hidden:
        same = func.upper(func.replace(bill_column, " ", "")) == h.measure
        if h.year is not None:
            same = and_(
                same,
                or_(
                    date_column.is_(None),
                    func.extract("year", date_column).in_([h.year - 1, h.year]),
                ),
            )
        matches.append(same)
    return or_(bill_column.is_(None), not_(or_(false(), *matches)))
