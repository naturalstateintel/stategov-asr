"""Check whether each voiceprint is the RIGHT person, and quarantine the ones that aren't.

Runs locally against the media DB. Read-only by default.

WHY THIS EXISTS
---------------
Voice auto-attribution writes names into transcript_segments at
`voice_match_threshold` cosine. An 18-hearing validation against 2,628
human-labelled segments measured that writer at 77.8% precision: 6 wrong names in
27 assignments. Part of the cause is that some profiles are not the person they
claim to be. Enrollment clips were cut from diarization clusters that a human
named, and if the cluster was really someone else the resulting profile is
internally consistent AND wrong. Similarity cannot detect that. Of 27 profiles
that could be checked, three were a different person: Stephen Meeks (+0.042),
Howard M. Beaty, Jr. (+0.143), Dwight Tosh (+0.282), against a genuine
cross-session level of about +0.75. Tosh's profile then matched a real cluster at
0.910 and wrote a wrong name.

THE TEST
--------
For each profile, find speech that a HUMAN labelled as that same person in a
DIFFERENT hearing (`transcript_segments.source_method='manual'`). Embed it and
compare against the profile centroid rebuilt with that hearing's clips removed.
Same speaker across sessions scores ~+0.75 on this corpus; a stranger ~+0.11.

  >= --confirm-at    profile agrees with its namesake  -> identity_verified_at
  <  --quarantine-at profile disagrees                 -> quarantined_at
  in between         ambiguous, left alone for a human

Quarantine never deletes clips. They are the evidence for the diagnosis and the
input to any later re-derive.

USAGE
-----
    cd modules/media
    # report only (default)
    railway run -s Postgres-Media -- ./.venv/bin/python scripts/verify_profiles.py
    # write verification + quarantine state
    railway run -s Postgres-Media -- ./.venv/bin/python scripts/verify_profiles.py --apply

`--limit` caps how many profiles are examined (audio download + ECAPA dominates
the runtime). `--audio-dir` reuses already-downloaded hearing audio.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from legtrack_media.speakers.embeddings import (  # noqa: E402
    _download_audio,
    _extract_from_waveform,
    _get_classifier,
    _load_audio,
)
from legtrack_media.speakers.profiles import centroid, cosine  # noqa: E402

MIN_LABELLED_MS = 20_000     # enough human-labelled speech to judge a voice
MAX_WINDOWS = 12
WINDOW_SEC = 4.0


def windows(spans: list[tuple[int, int]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s_ms, e_ms in spans:
        s, e = s_ms / 1000.0, e_ms / 1000.0
        while e - s >= 1.5 and len(out) < MAX_WINDOWS:
            stop = min(e, s + WINDOW_SEC)
            out.append((s, stop))
            s = stop
    return out


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="write identity_verified_at / quarantined_at (default: report only)")
    ap.add_argument("--confirm-at", type=float, default=0.55)
    ap.add_argument("--quarantine-at", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--audio-dir", default=os.environ.get("AUDIO_DIR", ""))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import asyncpg

    url = os.environ.get("DATABASE_PUBLIC_URL") or os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_PUBLIC_URL not set (run under `railway run -s Postgres-Media`)")

    conn = await asyncpg.connect(url)
    try:
        # Deliberately does NOT select the trust columns: the report must run
        # against a database where alembic 0022 has not been applied yet, so the
        # audit can be done and reviewed BEFORE anyone changes the schema.
        profiles = await conn.fetch(
            "SELECT id, speaker_kind, legislator_id, external_speaker_id "
            "FROM voice_profiles"
        )
        if args.apply:
            has_cols = await conn.fetchval(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_name='voice_profiles' "
                "  AND column_name IN ('identity_verified_at','quarantined_at')"
            )
            if has_cols != 2:
                raise SystemExit(
                    "--apply needs alembic 0022_voice_profile_trust. Run "
                    "`alembic upgrade head` against this database first, or drop "
                    "--apply to just read the report."
                )
        clips = await conn.fetch(
            "SELECT voice_profile_id, hearing_id, embedding FROM voice_enrollment_clips"
        )
        # human-labelled speech, grouped so we can find each profile's namesake
        labelled = await conn.fetch(
            "SELECT s.hearing_id, s.legislator_id, s.external_speaker_id, "
            "       s.start_ms, s.end_ms, h.audio_url "
            "FROM transcript_segments s JOIN hearings h ON h.id = s.hearing_id "
            "WHERE s.source_method = 'manual' AND h.audio_url IS NOT NULL "
            "  AND (s.legislator_id IS NOT NULL OR s.external_speaker_id IS NOT NULL)"
        )
    finally:
        await conn.close()

    by_profile: dict[str, list[dict]] = defaultdict(list)
    for c in clips:
        emb = [float(x) for x in (c["embedding"] or [])]
        if emb:
            by_profile[str(c["voice_profile_id"])].append(
                {"hearing_id": str(c["hearing_id"]), "emb": emb}
            )

    # identity key -> hearing -> labelled spans (+ audio url)
    spans: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(
        lambda: {"spans": [], "audio": None, "ms": 0}))
    for r in labelled:
        key = str(r["legislator_id"] or r["external_speaker_id"])
        slot = spans[key][str(r["hearing_id"])]
        slot["spans"].append((int(r["start_ms"]), int(r["end_ms"])))
        slot["audio"] = r["audio_url"]
        slot["ms"] += int(r["end_ms"]) - int(r["start_ms"])

    clf = _get_classifier()
    if clf is None:
        raise SystemExit("ECAPA model unavailable (speechbrain not installed?)")
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "verify-profiles"
    tmp.mkdir(parents=True, exist_ok=True)
    audio_dir = Path(args.audio_dir) if args.audio_dir else None

    results, examined = [], 0
    for p in profiles:
        pid = str(p["id"])
        key = str(p["legislator_id"] or p["external_speaker_id"])
        mine = by_profile.get(pid) or []
        if not mine:
            results.append({"profile_id": pid, "identity": key, "verdict": "no_clips"})
            continue
        enrolled_hearings = {c["hearing_id"] for c in mine}
        # A usable test hearing is any hearing with enough human-labelled speech for
        # this identity, PROVIDED the profile still has clips from somewhere else to
        # build a reference from. The test hearing is allowed to be one of the
        # profile's own enrollment sources, because its clips are removed from the
        # reference below (leave-one-hearing-out) — requiring the hearing to be
        # entirely outside enrollment threw away almost every testable profile,
        # since enrollment and human labelling largely happened on the same
        # hearings.
        options = [
            (hid, slot) for hid, slot in spans.get(key, {}).items()
            if slot["ms"] >= MIN_LABELLED_MS
            and any(c["hearing_id"] != hid for c in mine)
        ]
        if not options:
            results.append({"profile_id": pid, "identity": key, "verdict": "untestable"})
            continue
        if args.limit and examined >= args.limit:
            results.append({"profile_id": pid, "identity": key, "verdict": "skipped_limit"})
            continue

        hid, slot = max(options, key=lambda o: o[1]["ms"])
        local = None
        if audio_dir:
            local = next(iter(audio_dir.glob(f"{hid}.*")), None)
        path = local or _download_audio(slot["audio"], tmp)
        wav, sr = _load_audio(str(path))
        obs = [
            e for s, e_ in windows(sorted(slot["spans"]))
            if (e := _extract_from_waveform(wav, sr, s, e_, clf)) is not None
        ]
        if len(obs) < 2:
            results.append({"profile_id": pid, "identity": key, "verdict": "no_audio_windows"})
            continue
        ref = centroid([c["emb"] for c in mine if c["hearing_id"] != hid])
        if not ref:
            results.append({"profile_id": pid, "identity": key, "verdict": "untestable"})
            continue
        sim = cosine(centroid(obs), ref)
        verdict = ("confirmed" if sim >= args.confirm_at
                   else "quarantine" if sim < args.quarantine_at else "ambiguous")
        results.append({
            "profile_id": pid, "identity": key, "verdict": verdict, "sim": round(sim, 4),
            "tested_against_hearing": hid, "labelled_sec": round(slot["ms"] / 1000),
            "clips": len(mine), "enrolled_hearings": len(enrolled_hearings),
        })
        examined += 1
        print(f"{verdict:11} sim={sim:+.3f}  profile {pid[:8]} identity {key[:8]} "
              f"({len(mine)} clips / {len(enrolled_hearings)}h, "
              f"vs {round(slot['ms']/1000)}s labelled elsewhere)")

    counts: dict[str, int] = defaultdict(int)
    for r in results:
        counts[r["verdict"]] += 1
    print("\n=== summary ===")
    for k in sorted(counts):
        print(f"  {k:16} {counts[k]}")
    print(f"\nA profile that is 'untestable' has never been checked by anything. Those are "
          f"the standing risk:\n  untestable + no_clips = "
          f"{counts['untestable'] + counts['no_clips']} of {len(profiles)} profiles.")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")

    if not args.apply:
        print("\nDRY RUN — nothing written. Re-run with --apply to record verification "
              "and quarantine state.")
        return 0

    now = datetime.now(timezone.utc)
    conn = await asyncpg.connect(url)
    try:
        async with conn.transaction():
            for r in results:
                if r["verdict"] == "confirmed":
                    await conn.execute(
                        "UPDATE voice_profiles SET identity_verified_at=$1, "
                        "identity_verified_sim=$2, quarantined_at=NULL, "
                        "quarantine_reason=NULL WHERE id=$3",
                        now, r["sim"], r["profile_id"],
                    )
                elif r["verdict"] == "quarantine":
                    await conn.execute(
                        "UPDATE voice_profiles SET quarantined_at=$1, quarantine_reason=$2, "
                        "identity_verified_at=NULL, identity_verified_sim=$3 WHERE id=$4",
                        now,
                        f"identity check failed: matched own human-labelled speech in "
                        f"hearing {r['tested_against_hearing']} at only {r['sim']:+.3f} "
                        f"(genuine cross-session is ~+0.75)",
                        r["sim"], r["profile_id"],
                    )
    finally:
        await conn.close()
    print(f"\napplied: {counts['confirmed']} verified, {counts['quarantine']} quarantined")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
