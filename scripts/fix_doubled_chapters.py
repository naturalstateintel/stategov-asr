"""One-off: apply the replay-tail chapter filter to ALREADY-STORED chapters of
doubled hearings — cleans copy2's leaked chapters with NO new LLM calls.

The stored chapters already reflect the LLM's segmentation of the trimmed (first-
copy) transcript; this just drops the trailing replay-tail cluster the post-filter
would have removed. Idempotent. Dry-run lists; --apply deletes the dropped rows.

  uv run python scripts/fix_doubled_chapters.py            # dry-run
  uv run python scripts/fix_doubled_chapters.py --apply
"""
from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import delete, select

from legtrack_media.chaptering import Chapter, _trim_replay_tail
from legtrack_media.db import sessionmaker
from legtrack_media.models import Hearing, HearingChapter


async def run(*, apply: bool) -> None:
    sm = sessionmaker()
    async with sm() as db:
        rows = (
            await db.execute(select(Hearing.id, Hearing.title, Hearing.post_processing_flags))
        ).all()
    flagged = [
        (hid, title)
        for hid, title, ppf in rows
        if ((ppf or {}).get("dedup_result") or {}).get("flagged")
    ]
    print(f"flagged-doubled hearings: {len(flagged)}")
    for hid, title in flagged:
        async with sm() as db:
            chs = list(
                (
                    await db.execute(
                        select(HearingChapter)
                        .where(HearingChapter.hearing_id == hid)
                        .order_by(HearingChapter.idx.asc())
                    )
                ).scalars()
            )
            objs = [Chapter(c.offset_s, c.label, c.bill, None, c.model, c.confidence) for c in chs]
            kept = _trim_replay_tail(objs)
            n_drop = len(objs) - len(kept)
            print(f"  {(title or '')[:42]:42}  {len(objs)} -> {len(kept)}  (drop {n_drop})")
            if apply and n_drop > 0:
                drop_idxs = [chs[i].idx for i in range(len(kept), len(chs))]
                await db.execute(
                    delete(HearingChapter).where(
                        HearingChapter.hearing_id == hid,
                        HearingChapter.idx.in_(drop_idxs),
                    )
                )
                await db.commit()


def main() -> None:
    p = argparse.ArgumentParser(description="Drop leaked replay-tail chapters from doubled hearings (no LLM).")
    p.add_argument("--apply", action="store_true", help="delete the dropped rows (default: dry-run)")
    args = p.parse_args()
    asyncio.run(run(apply=args.apply))


if __name__ == "__main__":
    main()
