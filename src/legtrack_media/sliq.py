"""Shared SLIQ Harmony ``GetNewData`` client (server-only).

Python port of the proven, shipped TS parser in
``stategov-app/src/server/stateleg-live-sliq.ts``. Reads Arkansas's SLIQ
``GetNewData`` delta feed — the same endpoint the SLIQ player polls — to recover,
for a recorded or live hearing:

  - the **top-level agenda items** (a chapter timeline; ``parentKey == '-1'``),
  - the **witness child nodes** (the rows the chapter parse FILTERS OUT,
    ``parentKey != '-1'`` — clerk-typed ``"- Name, Title, Org"`` with a startTime),
  - the **chapter baseline** (earliest reached top-level ``startTime``), shared with
    the duplicate-recording detector and the LLM chaptering pass.

The HTTP fetch (``fetch_get_new_data``) is intentionally separated from the pure
parse functions so the parsers unit-test against a captured fixture without
network. This is the common GetNewData client referenced by W1 (Detector 1
agenda span), W2 (witnesses) and W4 (chapter baseline) in the substrate plan.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import httpx

SLIQ_HOST = "https://sg001-harmony.sliq.net"
CUSTOMER = "00284"  # Arkansas
# Far-back cursor: GetNewData returns everything modified since this point — i.e.
# the hearing's whole current agenda/speaker set on every call.
REPLAY_CURSOR = "2024-01-01T00:00:00.0000000"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# A bill/measure number leads an agenda item's text (procedural items don't match).
_BILL_RE = re.compile(r"^\s*([A-Z]{1,4}\d+)\b")


def get_new_data_url(content_id: str) -> str:
    """Build the GetNewData URL for a SLIQ content id (port of ``getNewDataUrl``)."""
    c = quote(REPLAY_CURSOR, safe="")
    return (
        f"{SLIQ_HOST}/{CUSTOMER}/Harmony/en/api/PowerBrowserData/GetNewData"
        f"?id={quote(str(content_id), safe='')}"
        f"&eventLast={c}&agendaLast={c}&speakerLast={c}&viewMode=1"
    )


# ---------------------------------------------------------------------------
# Pure parse helpers (no network — unit-testable against a captured fixture)
# ---------------------------------------------------------------------------


def _slot0_tag(slot0: Any, tag: str) -> str:
    """Read ``slot0.textTags[tag].text`` defensively, coercing to str."""
    try:
        tags = slot0.get("textTags") if isinstance(slot0, dict) else None
        v = tags.get(tag, {}).get("text") if isinstance(tags, dict) else None
    except (AttributeError, TypeError):
        return ""
    if isinstance(v, str):
        return v
    return "" if v is None else str(v)


def parse_status(slot0: Any) -> str:
    """MEETINGSTATUS: -1 ended, -3 cancelled, positive = live, 0 = not-started.

    Mirrors the TS ``parseStatus``: an empty/missing tag is ``unknown`` (must not
    coerce to 0 → "not-started").
    """
    raw = _slot0_tag(slot0, "MEETINGSTATUS").strip()
    if raw == "-1":
        return "ended"
    if raw == "-3":
        return "cancelled"
    if raw == "":
        return "unknown"
    try:
        n = float(raw)
    except ValueError:
        return "unknown"
    if n > 0:
        return "live"
    if n == 0:
        return "not-started"
    return "unknown"


def bill_number(text: str) -> str | None:
    """Parse a leading measure number (``HB1050``) from agenda text, else None."""
    m = _BILL_RE.match(text or "")
    return m.group(1) if m else None


def is_top_level_node(node: dict[str, Any]) -> bool:
    """True for a TOP-LEVEL agenda item (a chapter), False for a child node.

    SLIQ nests witness / sub-report rows under their parent item, each with its
    own startTime a few seconds after the parent. A top-level node carries
    ``parentKey == '-1'`` (SLIQ's root marker); children carry their parent's key.
    Port of ``isTopLevelAgendaNode``.
    """
    pk = node.get("parentKey") if isinstance(node, dict) else None
    return pk is None or pk == "-1" or pk == -1 or pk == ""


def _clean_chapter_label(raw: str) -> str:
    """Strip a leading enumerator ("E. ", "1) ") and trailing bracket refs."""
    t = (raw or "").strip()
    t = re.sub(r"^[A-Z0-9]{1,3}[.)]\s+", "", t)
    while re.search(r"\s*\[[^\]]*\]\s*$", t):
        t = re.sub(r"\s*\[[^\]]*\]\s*$", "", t)
    return t.strip()


def _parse_ms_date(raw: Any) -> float | None:
    """Best-effort parse of a SLIQ ISO-ish startTime to epoch milliseconds.

    Returns None for missing / unparseable values (which must never masquerade as
    "reached"). SLIQ emits venue-local wall-clock ISO strings; we only ever use
    these for relative ordering + offsets, so a naive parse is sufficient.
    """
    if not isinstance(raw, str) or not raw:
        return None
    from datetime import datetime

    s = raw.strip()
    # Normalize a trailing Z and trim sub-millisecond precision Python can't take.
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # SLIQ sometimes emits 7-digit fractional seconds; datetime takes at most 6.
    frac = re.search(r"\.(\d+)", s)
    if frac and len(frac.group(1)) > 6:
        s = s.replace("." + frac.group(1), "." + frac.group(1)[:6])
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt.timestamp() * 1000.0


def _agenda_slot(data: Any) -> list[dict[str, Any]]:
    """Slot 1 of the 8-slot GetNewData array = the agenda node list."""
    arr = data if isinstance(data, list) else []
    if len(arr) > 1 and isinstance(arr[1], list):
        return [n for n in arr[1] if isinstance(n, dict)]
    return []


def top_level_agenda_items(data: Any) -> list[dict[str, Any]]:
    """The top-level agenda items (chapters): ``parentKey == '-1'`` nodes.

    Returns ``{text, label, bill, start_time}`` dicts in feed order. ``start_time``
    is the raw SLIQ string or None if the node was not reached.
    """
    out: list[dict[str, Any]] = []
    for node in _agenda_slot(data):
        if not is_top_level_node(node):
            continue
        text = node.get("text")
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            continue
        st = node.get("startTime")
        st = st if isinstance(st, str) and st else None
        # Normalize a present-but-unparseable startTime to None.
        if st is not None and _parse_ms_date(st) is None:
            st = None
        out.append(
            {
                "text": text,
                "label": _clean_chapter_label(text),
                "bill": bill_number(text),
                "start_time": st,
            }
        )
    return out


def chapter_baseline_ms(data: Any) -> float | None:
    """Earliest reached top-level ``startTime`` in epoch ms, or None.

    This is the recording's ≈gavel ≈ start — offsets for witnesses and chapters
    are measured relative to it. Shared with W1 Detector 1 and W4.
    """
    times = [
        _parse_ms_date(item["start_time"])
        for item in top_level_agenda_items(data)
        if item["start_time"] is not None
    ]
    times = [t for t in times if t is not None]
    return min(times) if times else None


def chapter_timeline(data: Any) -> list[dict[str, Any]]:
    """YouTube-style chapters: reached top-level items with offsets from baseline.

    Each entry: ``{label, bill, offset_seconds, start_time}``. Returns [] when
    nothing is timed. Port of ``getHearingChapters`` parsing.
    """
    timed: list[tuple[float, dict[str, Any]]] = []
    for item in top_level_agenda_items(data):
        if item["start_time"] is None:
            continue
        t = _parse_ms_date(item["start_time"])
        if t is None:
            continue
        timed.append((t, item))
    if not timed:
        return []
    timed.sort(key=lambda x: x[0])
    base = timed[0][0]
    out: list[dict[str, Any]] = []
    for t, item in timed:
        out.append(
            {
                "label": item["label"],
                "bill": item["bill"],
                "offset_seconds": max(0, round((t - base) / 1000.0)),
                "start_time": item["start_time"],
            }
        )
    return out


# Strip a leading "- " / "• " bullet the clerk types before a witness name.
# The en/em dashes are intentional — clerks paste both, so keep them in the class.
_WITNESS_LEAD_RE = re.compile(r"^[-•–—\s]+")  # noqa: RUF001

# A leading enumerator the clerk types before a child row ("1. ", "2) "). Stripped
# so the parsed name is clean. The NUMBER ITSELF IS NOT A WITNESS/REPORT SIGNAL —
# clerks number witnesses too ("1. Ashley Davis, Director, ADH"), so the number
# must never be used to exclude a row.
_ENUM_LEAD_RE = re.compile(r"^\d+\s*[.)]\s*")

# A child row whose NAME SLOT (first comma-part) reads like a report/agenda title,
# not a person — these are agenda sub-structure nested under an item, not witnesses
# ("Quarterly Performance Report, …", "Biannual Overturned Investigations Report").
# Keyed on the name slot only, where a real person's name never carries these words.
_REPORT_KW_RE = re.compile(
    r"\b(report|minutes|update|presentation|overview|recess|adjournment)\b",
    re.IGNORECASE,
)

# "Huntsville School District - Mr. Bailey Cotton, Director of Facilities, Safety,
# and Technology": the clerk typed the organization first, then a dash and an
# honorific. Only the honorific makes the split safe; "DFA - Revenue Services"
# style rows (no honorific) are agency names and stay as typed.
_ORG_DASH_PERSON_RE = re.compile(
    r"^(?P<org>.+?)\s[-\u2013\u2014]\s(?:Mr|Ms|Mrs|Miss|Dr|Hon)\.?\s+(?P<name>\S.*)$")

# A child agenda row that is a BILL / MEASURE under consideration, not a person —
# e.g. "ISP 2025-069 by Representative Perry – An act to amend the law concerning
# motor vehicles…". On bill-heavy agendas (Revenue & Taxation, Judiciary) these
# child nodes outnumber witnesses and the comma-split otherwise files them as
# phantom speakers ("ISP 2025-069 by Representative Perry …"). Matched on either a
# leading measure designator (ISP / HB / SB / HCR / SJR …, space-tolerant, which
# the digit-adjacent _BILL_RE misses) OR the canonical "An act …" bill phrasing.
_MEASURE_RE = re.compile(
    r"^(?:ISP|H\.?B|S\.?B|H\.?R|S\.?R|H\.?C\.?R|S\.?C\.?R|H\.?J\.?R|S\.?J\.?R)\.?\s*\d"
    r"|\bAn act (?:to|concerning|for|regarding|relating|providing|establishing)\b",
    re.IGNORECASE,
)


def _dedupe_norm(s: str | None) -> str:
    """Punctuation-insensitive key part for witness de-dup (commas/periods/space)."""
    return re.sub(r"[\s,.]+", " ", (s or "").casefold()).strip()


def parse_witnesses(data: Any, baseline_ms: float | None = None) -> list[dict[str, Any]]:
    """Extract WITNESS rows — the CHILD agenda nodes the chapter parse filters out.

    The inverse of ``is_top_level_node``: nodes with ``parentKey != '-1'`` are the
    clerk-typed witness / sub-report rows, e.g. ``"- Tiffany Wright, Director,
    DCFS"``. We split the (de-bulleted) text on commas into up to three parts →
    ``name`` / ``title`` / ``org``. ``raw_text`` preserves the verbatim node text so
    a future LLM/regex re-parse needs no re-fetch (a witness whose title itself
    contains commas will mis-split — acceptable for v1, raw_text is the safety net).

    ``start_seconds`` is the node's offset from ``baseline_ms`` (the chapter
    baseline), or None when the node has no usable startTime. When ``baseline_ms``
    is None it is computed from the data's own top-level baseline.

    Two conservative cleanups so the witness rail stays trustworthy (hide-not-fake):
      - SUB-REPORT children whose name slot reads like a report title ("Quarterly
        Performance Report, …") are agenda sub-structure, not witnesses — excluded
        via ``_REPORT_KW_RE``. The leading enumerator is stripped but NEVER used to
        exclude: clerks number witnesses too ("1. Ashley Davis, Director, ADH"), so
        the bias is to keep anything that looks like a person.
      - a witness who presents under more than one agenda item is de-duped on
        name+title+org (after stripping trailing ``[…]`` exhibit refs).

    KNOWN LIMITATION: a presenter whose name the clerk types INTO a *top-level*
    agenda title (e.g. "E. Review of … (CACD), Jeff Drew") is not captured — only
    structured child rows are. Extracting names from free-form titles is a fuzzy,
    false-positive-prone job left to a later entity-resolution pass, not guessed here.

    Returns dicts: ``{name, title, org, raw_text, start_time, start_seconds,
    agenda_position}`` in feed order.
    """
    if baseline_ms is None:
        baseline_ms = chapter_baseline_ms(data)

    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    position = 0
    for node in _agenda_slot(data):
        if is_top_level_node(node):
            continue
        raw = node.get("text")
        raw = raw.strip() if isinstance(raw, str) else ""
        if not raw:
            continue

        cleaned = _WITNESS_LEAD_RE.sub("", raw).strip()
        if not cleaned:
            continue
        # Strip a leading enumerator ("1. ", "2) ") so the name is clean. The number
        # is NOT a witness/report signal — numbered witnesses are common.
        cleaned = _ENUM_LEAD_RE.sub("", cleaned).strip()
        # Drop trailing bracket refs ("DCFS [Exhibits D1-D3]" -> "DCFS") so the
        # same witness presenting under two agenda items dedupes cleanly. raw_text
        # below still preserves the verbatim node text for a future re-parse.
        while re.search(r"\s*\[[^\]]*\]\s*$", cleaned):
            cleaned = re.sub(r"\s*\[[^\]]*\]\s*$", "", cleaned).strip()
        if not cleaned:
            continue
        # Exclude BILL / MEASURE rows ("ISP 2025-069 by Representative Perry – An
        # act to amend…"). On bill-heavy agendas these child nodes would otherwise
        # be filed as phantom witnesses. Checked on the full cleaned text (the
        # designator leads it; "An act…" follows), before the comma-split.
        if _MEASURE_RE.search(cleaned):
            continue
        parts = [p.strip() for p in cleaned.split(",")]
        parts = [p for p in parts if p]
        if not parts:
            continue
        # Exclude agenda SUB-REPORT rows: the name slot reads like a report title,
        # not a person. This keeps numbered *witnesses* while dropping numbered
        # *reports* — biasing toward never losing a real witness (hide-not-fake).
        if _REPORT_KW_RE.search(parts[0]):
            continue
        name = parts[0]
        title = parts[1] if len(parts) > 1 else None
        # Everything after the title collapses into org (handles "DCFS" or a
        # multi-token agency that the clerk didn't comma-split further).
        org = ", ".join(parts[2:]) if len(parts) > 2 else None
        lead = _ORG_DASH_PERSON_RE.match(name)
        if lead:
            # The org came first, so every comma-part after the name is the title.
            name, org = lead["name"].strip(), lead["org"].strip()
            title = ", ".join(parts[1:]) or None

        # De-dupe a witness who presents under more than one agenda item. The key
        # is punctuation-insensitive (collapse commas/periods/space + casefold) so
        # the same person typed two ways ("ASBN, ADH" vs "ASBN ADH") collapses.
        dedupe_key = tuple(_dedupe_norm(p) for p in (name, title, org))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        st_raw = node.get("startTime")
        st_raw = st_raw if isinstance(st_raw, str) and st_raw else None
        st_ms = _parse_ms_date(st_raw) if st_raw else None
        start_seconds: float | None = None
        if st_ms is not None and baseline_ms is not None:
            start_seconds = max(0.0, round((st_ms - baseline_ms) / 1000.0))

        out.append(
            {
                "name": name,
                "title": title,
                "org": org,
                "raw_text": raw,
                "start_time": st_raw,
                "start_seconds": start_seconds,
                "agenda_position": position,
            }
        )
        position += 1
    return out


def parse_get_new_data(content_id: str, data: Any) -> dict[str, Any]:
    """Parse a raw GetNewData 8-slot array into a hearing snapshot.

    Exported for unit testing against a captured fixture. Returns title / location
    / status plus the top-level agenda, witnesses, and the chapter timeline.
    """
    arr = data if isinstance(data, list) else []
    slot0 = arr[0] if len(arr) > 0 and isinstance(arr[0], dict) else {}
    baseline = chapter_baseline_ms(data)
    return {
        "content_id": str(content_id),
        "title": _slot0_tag(slot0, "TITLE") or "(untitled)",
        "location": _slot0_tag(slot0, "LOCATION"),
        "status": parse_status(slot0),
        "agenda": top_level_agenda_items(data),
        "witnesses": parse_witnesses(data, baseline),
        "chapters": chapter_timeline(data),
    }


# ---------------------------------------------------------------------------
# HTTP fetch (network — kept separate from the pure parsers above)
# ---------------------------------------------------------------------------


async def fetch_get_new_data(
    content_id: str, *, timeout: float = 15.0
) -> Any:
    """GET the raw GetNewData JSON for a content id (server-side; SLIQ has no CORS).

    Returns the decoded 8-slot array (or whatever SLIQ returns). Raises
    ``httpx.HTTPError`` on a transport/status failure — callers in the
    post-transcription hook swallow that so a SLIQ outage never breaks ingest.
    """
    url = get_new_data_url(content_id)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json,text/html",
            },
        )
        resp.raise_for_status()
        return resp.json()
