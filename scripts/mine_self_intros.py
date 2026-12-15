"""Mine public AR transcripts. Default output is JSON. Only --apply contacts People."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys

import httpx
from sqlalchemy import select, text

from legtrack_media.ai_content.recap_notify import is_safe_endpoint
from legtrack_media.config import get_settings
from legtrack_media.db import session_scope
from legtrack_media.models import Hearing, TranscriptSegment
from legtrack_media.speakers.evidence.patterns import intro_metadata
from legtrack_media.speakers.segment_repair import is_repair_piece

FIELDS = ("stated_name", "stated_org", "stated_title", "hearing_id", "scheduled_meeting_id", "segment_idx", "start_ms", "quote")


def extract(row, seen):
    ev = row.evidence if isinstance(row.evidence, dict) else {}
    if ev.get("kind") == "swipe_reject" or is_repair_piece(ev):
        return None
    info = intro_metadata(row.text or "")
    if not info:
        return None
    # Keep independent hearing receipts and distinct roles for a returning witness.
    key = (row.hearing_id, *((info[f] or "").casefold() for f in FIELDS[:3]))
    if key in seen:
        return None
    seen.add(key)
    meeting_id = getattr(row, "platform_scheduled_meeting_id", None)
    return {
        **info,
        "hearing_id": str(row.hearing_id),
        "scheduled_meeting_id": str(meeting_id) if meeting_id else None,
        "segment_idx": row.idx,
        "start_ms": row.start_ms,
    }


def build_upsert_payloads(records, *, jurisdiction: str = "AR", source: str = "media_self_intro_miner"):
    """Group mined records per hearing into platform-api HearingUpsertIn payloads."""
    grouped: dict[str, dict] = {}
    for rec in records:
        hid = rec["hearing_id"]
        entry = grouped.setdefault(
            hid,
            {
                "hearing_id": hid,
                "scheduled_meeting_id": rec.get("scheduled_meeting_id"),
                "jurisdiction": jurisdiction,
                "source": source,
                "witnesses": [],
            },
        )
        if not entry["scheduled_meeting_id"] and rec.get("scheduled_meeting_id"):
            entry["scheduled_meeting_id"] = rec["scheduled_meeting_id"]
        entry["witnesses"].append(
            {
                "stated_name": rec["stated_name"],
                "stated_org": rec.get("stated_org"),
                "stated_title": rec.get("stated_title"),
                "first_seg_idx": rec["segment_idx"],
                "start_ms": rec["start_ms"],
                "attribution_status": "self_identified",
                "receipts": [
                    {
                        "kind": "self_intro",
                        "segment_idx": rec["segment_idx"],
                        "start_ms": rec["start_ms"],
                        "quote": rec["quote"],
                    }
                ],
            }
        )
    return list(grouped.values())


async def scan():
    s = TranscriptSegment
    query = (select(s.hearing_id, Hearing.platform_scheduled_meeting_id, s.idx, s.start_ms, s.text, s.evidence)
             .join(Hearing, Hearing.id == s.hearing_id)
             .where(Hearing.jurisdiction == "AR", Hearing.superseded_by_hearing_id.is_(None),
                    s.source_method != "mixed")
             .order_by(s.hearing_id, s.idx).execution_options(yield_per=1000))
    records, seen = [], set()
    async with session_scope() as db:
        await db.execute(text("SET TRANSACTION READ ONLY"))
        async for row in await db.stream(query):
            if record := extract(row, seen):
                records.append(record)
    return records


async def apply(records):
    settings = get_settings()
    url = settings.platform_api_base.rstrip("/") + "/api/internal/people/upsert-from-hearing"
    token = settings.platform_service_token.strip()
    if not token or not is_safe_endpoint(url):
        raise SystemExit("People requires a configured service token and a secure platform endpoint")
    payloads = build_upsert_payloads(records)
    async with httpx.AsyncClient(headers={"x-stategov-service-token": token}, timeout=20) as client:
        for payload in payloads:
            response = await client.post(url, json=payload)
            response.raise_for_status()


def output(records, fmt, stream):
    if fmt == "csv":
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    else:
        json.dump(records, stream, ensure_ascii=False)
        stream.write("\n")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--apply", action="store_true", help="POST each receipt to the People API")
    args = parser.parse_args()
    records = await scan()
    if args.apply:
        await apply(records)
    else:
        output(records, args.format, sys.stdout)


if __name__ == "__main__":
    asyncio.run(main())
