"""Committee roster from a meeting's published arkleg agenda (speaker-ID v2).

Committee agendas open with the member block, one or more legislators per line,
each "Sen. Name" or "Rep. Name" (or "Senator" / "Representative") with an
optional role after a comma:

    Sen. Ben Gilmore, Chair Rep. Sonia Eubanks Barker, Chair Rep. Jessie McGruder
    Sen. Reginald Murdock, Vice-Chair Rep. Mary Bentley, Vice-Chair Rep. Lincoln Barnett

That block is the meeting's own roster: dated, published by the legislature, and
covering both committees of a joint meeting. v2 reads it when the hearing has no
session-scoped committee roster. Only the block before the first agenda item
counts, so "Sen. X, Rep. Y, Co-Chairs" lines inside the items (subcommittee
reports) are never read as this meeting's roster. Within that part, runs of
member lines with at least two members are read (a lone name is a letterhead,
e.g. the parent committee's chair). A name must resolve to one legislator of
the right chamber; anything else is skipped. Pure: no I/O.
"""
from __future__ import annotations

import re

from ..evidence.roster import match_legislator

_ITEM = re.compile(r"^\s*(?:[A-Z]\.|\d+\.|REGULAR AGENDA|CONSENT AGENDA|Number\s+Sponsor|Non-Legislative)", re.I)
_PIECE = re.compile(r"(?<![A-Za-z])(?=(?:Sen\.|Rep\.|Senator|Representative)\s)")
_ENTRY = re.compile(r"^(Sen\.|Rep\.|Senator|Representative)\s+(.+?)"
                    r"(?:,\s*(Co-Chair|Chair|Chairman|Chairwoman|Vice-Chair|Vice Chair|ex officio))?\s*$", re.I)
_ROLE = {"co-chair": "co_chair", "chair": "chair", "chairman": "chair", "chairwoman": "chair",
         "vice-chair": "vice_chair", "vice chair": "vice_chair", "ex officio": "member"}
MIN_RESOLVED = 5  # fewer resolved members than this is not a committee roster


def agenda_roster(text: str | None, legislators: list[dict]) -> dict[str, str]:
    """{legislator id: role} from the agenda's member block, or {} when there is
    no usable block. Roles: chair, co_chair, vice_chair, member."""
    if not text:
        return {}
    by_chamber = {c: [r for r in legislators if str(r.get("chamber") or "").upper().startswith(c)] for c in "SH"}
    out: dict[str, str] = {}
    block: list[re.Match] = []

    def flush() -> None:
        if len(block) >= 2:
            for m in block:
                pool = by_chamber["S" if m.group(1).lower().startswith("sen") else "H"]
                hit = match_legislator(m.group(2).strip(), pool)
                if hit is not None:
                    out[hit[0]] = _ROLE.get((m.group(3) or "").lower(), "member")
        block.clear()

    for line in text.splitlines():
        if _ITEM.match(line):
            if out or block:
                break
            continue
        pieces = [p.strip() for p in _PIECE.split(line) if p.strip()]
        entries = [m for p in pieces if (m := _ENTRY.match(p))]
        if entries:
            block.extend(entries)
        elif line.strip():
            flush()
    flush()
    return out if len(out) >= MIN_RESOLVED else {}
