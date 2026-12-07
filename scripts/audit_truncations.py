#!/usr/bin/env python3
"""Truncated-capture monitor — the signal that caught the SLIQ live/DVR bug.

For every AR hearing with a SLIQ content id, compare what we SHOW
(``content_duration_ms`` from the public media-api) against SLIQ's authoritative
meeting length (``actualDuration`` from GetNewData). A capture far short of the
true length is a probable truncated/looped live capture — the failure mode the
dedup loop-detector MISSES whenever a tail-only DVR grab doesn't happen to replay
(``content_duration_ms == duration_ms``, so nothing ever flags it).

This is read-only. Run on demand, or wire to launchd/cron for a standing monitor.

    python -m legtrack_media.scripts.audit_truncations            # AR, ratio<0.6
    python audit_truncations.py --threshold 0.6 --jurisdiction AR

Exit code is non-zero when any suspect is found (so a cron can alert on it).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request

MEDIA_API = "http://localhost:8001"
SLIQ_HOST = "https://sg001-harmony.sliq.net"
SLIQ_CUSTOMER = "00284"  # Arkansas
SLIQ_CURSOR = "2024-01-01T00:00:00.0000000"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_DUR_RE = re.compile(r"(?:(\d+)\s*Hour)?\D*(\d+)\s*Minute", re.IGNORECASE)


def _get_json(url: str, timeout: float = 25.0):
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json,text/html"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _sliq_get_new_data_url(content_id: str) -> str:
    c = urllib.parse.quote(SLIQ_CURSOR, safe="")
    return (
        f"{SLIQ_HOST}/{SLIQ_CUSTOMER}/Harmony/en/api/PowerBrowserData/GetNewData"
        f"?id={urllib.parse.quote(str(content_id), safe='')}"
        f"&eventLast={c}&agendaLast={c}&speakerLast={c}&viewMode=1"
    )


def sliq_true_minutes(content_id: str) -> float | None:
    """SLIQ's authoritative meeting length in minutes from GetNewData
    ``actualDuration`` (e.g. '2 Hours 57 Minutes'), or None when unavailable."""
    try:
        data = _get_json(_sliq_get_new_data_url(content_id))
    except Exception:
        return None
    slot0 = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
    raw = ((slot0.get("textTags") or {}).get("actualDuration") or {}).get("text") or ""
    m = _DUR_RE.search(raw)
    if not m:
        return None
    hours = int(m.group(1)) if m.group(1) else 0
    minutes = int(m.group(2))
    total = hours * 60 + minutes
    return float(total) or None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jurisdiction", default="AR")
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Flag hearings shown at less than this fraction of SLIQ true length.",
    )
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    listing = _get_json(
        f"{MEDIA_API}/api/modules/media/hearings"
        f"?jurisdiction={args.jurisdiction}&limit={args.limit}"
    )
    hearings = listing.get("hearings", [])
    suspects: list[dict] = []
    checked = 0
    for h in hearings:
        cid = h.get("sliq_content_id")
        shown_ms = h.get("content_duration_ms")
        if not cid or not shown_ms:
            continue
        true_min = sliq_true_minutes(cid)
        if not true_min:
            continue
        checked += 1
        shown_min = shown_ms / 60000.0
        ratio = shown_min / true_min
        if ratio < args.threshold:
            suspects.append(
                {
                    "date": h.get("date"),
                    "content_id": cid,
                    "shown_min": round(shown_min, 1),
                    "true_min": round(true_min, 1),
                    "ratio": round(ratio, 2),
                    "flagged_loop": h.get("content_duration_ms") != h.get("duration_ms"),
                    "title": (h.get("title") or "")[:46],
                }
            )

    print(f"Checked {checked} AR hearings with a SLIQ content id.")
    if not suspects:
        print("No suspected truncations.")
        return 0
    suspects.sort(key=lambda s: s["ratio"])
    print(f"\n{len(suspects)} SUSPECTED TRUNCATION(S) (shown < {args.threshold:.0%} of SLIQ true):\n")
    print(f"{'date':<12}{'cid':<8}{'shown':>7}{'true':>8}{'ratio':>7}  loop?  title")
    for s in suspects:
        loop = "LOOP" if s["flagged_loop"] else "silent"
        print(
            f"{s['date']:<12}{s['content_id']:<8}{s['shown_min']:>6}m{s['true_min']:>7}m"
            f"{s['ratio']:>7}  {loop:<6} {s['title']}"
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
