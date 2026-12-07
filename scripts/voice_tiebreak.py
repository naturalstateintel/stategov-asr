"""Voice-fingerprint TIEBREAKER for two-way speaker attribution.

Read-only. Never writes to any database.

The problem this solves is NOT open-set speaker ID. Transcript evidence
(recognition / thanks / self-intro) already names most diarization clusters.
What is left is always a choice between exactly TWO named candidates who both
already have enrolled voiceprints:

  * joint Senate+House committees have two chairs of record and one gavel;
  * a surname collision ("Representative Richardson." with two Richardsons).

This script scores a cluster's ECAPA embedding against the two candidates'
enrolled centroids and either picks one or REFUSES.

Two things it does that a naive version would not:

1. LEAVE-ONE-HEARING-OUT (LOHO). Enrollment clips are frequently drawn from
   the very hearing under test. Scoring against those is circular and inflates
   similarity by a wide margin (same room, same mic, same session). Every
   reference centroid here is rebuilt with the test hearing's clips removed.
   Use --allow-leak only to demonstrate how big the inflation is.

2. POPULATION CALIBRATION. Before trusting any score, it measures the
   genuine/impostor separation on this corpus itself: for every enrolled
   speaker with clips in 2+ hearings, cosine(one hearing's clips, the rest)
   is a genuine cross-session pair, and cosine(one hearing's clips, some other
   speaker's centroid) is an impostor pair. Thresholds come from that
   distribution, not from taste.

Usage
-----
  # one-time: dump reference embeddings out of the media DB (needs Railway)
  railway run -s Postgres-Media -- sh -c \
      './.venv/bin/python scripts/voice_tiebreak.py cache-refs --out refs.json'

  # population calibration (no audio needed)
  ./.venv/bin/python scripts/voice_tiebreak.py calibrate --refs refs.json

  # score clusters in a hearing
  ./.venv/bin/python scripts/voice_tiebreak.py score --refs refs.json \
      --audio https://.../hearing.mp3 --transcript utterances.json \
      --hearing-id <uuid> --case A=<uuidA>,<uuidB>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
from pathlib import Path

# Allow running straight from modules/media without an install step.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from legtrack_media.speakers.embeddings import (  # noqa: E402
    EMBEDDING_DIM,
    _download_audio,
    _extract_from_waveform,
    _get_classifier,
    _load_audio,
)
from legtrack_media.speakers.profiles import centroid, cosine  # noqa: E402

# Chunking of cluster speech. ECAPA wants >=1s; long turns are split so one
# 200-second answer contributes many independent looks rather than a single
# truncated 30-second one (MAX_SEGMENT_DURATION in embeddings.py silently
# clips anything longer).
MIN_CHUNK_SEC = 1.5
MAX_CHUNK_SEC = 20.0

# --- decision gate, set from the population calibration in `calibrate` ---
# ACCEPT_SIM   impostor p99 on this corpus is 0.407; 0.45 sits just above it.
# ACCEPT_MARGIN 0.30 gives 99.96% precision (6 wrong in 13,762) at 91.7%
#              coverage over 15,004 held-out two-way pairs.
# RANK1        the winner must also be the nearest profile in the whole
#              enrolled population, not merely the nearer of the two asked
#              about. Catches a cluster that is really some third person.
# EXCLUDE_SIM  a candidate scoring below this is ruled OUT: no genuine
#              cross-session pair in 121 trials scored under 0.053, and the
#              impostor MEAN is 0.112, so <0.10 is worse than a stranger.
ACCEPT_SIM = 0.45
ACCEPT_MARGIN = 0.30
EXCLUDE_SIM = 0.10
MIN_SPEECH_SEC = 8.0


# --------------------------------------------------------------------------
# reference cache
# --------------------------------------------------------------------------

async def _dump_refs(out_path: Path) -> None:
    import asyncpg

    url = os.environ.get("DATABASE_PUBLIC_URL") or os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_PUBLIC_URL not in environment (run under `railway run`)")
    conn = await asyncpg.connect(url)
    try:
        profiles = await conn.fetch(
            "SELECT id, speaker_kind, legislator_id, external_speaker_id, sample_count "
            "FROM voice_profiles"
        )
        clips = await conn.fetch(
            "SELECT voice_profile_id, hearing_id, start_ms, end_ms, embedding "
            "FROM voice_enrollment_clips"
        )
    finally:
        await conn.close()

    by_profile: dict[str, list[dict]] = {}
    for c in clips:
        emb = list(c["embedding"] or [])
        if len(emb) != EMBEDDING_DIM:
            continue
        by_profile.setdefault(str(c["voice_profile_id"]), []).append(
            {
                "hearing_id": str(c["hearing_id"]),
                "start_ms": c["start_ms"],
                "end_ms": c["end_ms"],
                "emb": [float(x) for x in emb],
            }
        )

    payload = []
    for p in profiles:
        pid = str(p["id"])
        payload.append(
            {
                "profile_id": pid,
                "kind": p["speaker_kind"],
                "legislator_id": str(p["legislator_id"]) if p["legislator_id"] else None,
                "external_speaker_id": (
                    str(p["external_speaker_id"]) if p["external_speaker_id"] else None
                ),
                "clips": by_profile.get(pid, []),
            }
        )
    out_path.write_text(json.dumps(payload))
    n_clips = sum(len(x["clips"]) for x in payload)
    print(f"wrote {out_path}: {len(payload)} profiles, {n_clips} clips")


def load_refs(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def ref_centroid(profile: dict, *, exclude_hearings: set[str]) -> tuple[list[float], int, set[str]]:
    """LOHO centroid: mean of this profile's clips with `exclude_hearings` dropped.

    Returns (centroid, n_clips_used, hearings_used). Empty centroid when every
    clip came from an excluded hearing — that identity has NO independent
    reference and must not be scored.
    """
    kept = [c for c in profile["clips"] if c["hearing_id"] not in exclude_hearings]
    if not kept:
        return [], 0, set()
    return centroid([c["emb"] for c in kept]), len(kept), {c["hearing_id"] for c in kept}


def by_legislator(refs: list[dict]) -> dict[str, dict]:
    return {p["legislator_id"]: p for p in refs if p["legislator_id"]}


# --------------------------------------------------------------------------
# population calibration
# --------------------------------------------------------------------------

def calibrate(refs: list[dict]) -> dict:
    """Genuine vs impostor separation measured on the enrollment corpus itself.

    Genuine  = cosine(one hearing's clips for speaker X, X's other hearings).
    Impostor = cosine(that same held-out hearing centroid, some OTHER speaker).

    This mirrors the production question exactly: a cluster observed in ONE
    session, scored against a centroid built from OTHER sessions.
    """
    # full centroids per profile, used as the impostor cohort
    full = {}
    for p in refs:
        if p["clips"]:
            full[p["profile_id"]] = centroid([c["emb"] for c in p["clips"]])

    genuine: list[float] = []
    impostor: list[float] = []
    impostor_max: list[float] = []   # hardest wrong candidate per trial
    trials = 0
    for p in refs:
        hearings = {c["hearing_id"] for c in p["clips"]}
        if len(hearings) < 2:
            continue
        for h in hearings:
            held = [c["emb"] for c in p["clips"] if c["hearing_id"] == h]
            rest = [c["emb"] for c in p["clips"] if c["hearing_id"] != h]
            if not held or not rest:
                continue
            q = centroid(held)
            genuine.append(cosine(q, centroid(rest)))
            trials += 1
            worst = 0.0
            for other_id, other_c in full.items():
                if other_id == p["profile_id"]:
                    continue
                s = cosine(q, other_c)
                impostor.append(s)
                worst = max(worst, s)
            impostor_max.append(worst)

    def pct(xs: list[float], q: float) -> float:
        if not xs:
            return float("nan")
        xs = sorted(xs)
        k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
        return xs[k]

    return {
        "trials": trials,
        "genuine_n": len(genuine),
        "genuine_mean": statistics.fmean(genuine) if genuine else float("nan"),
        "genuine_p05": pct(genuine, 0.05),
        "genuine_p25": pct(genuine, 0.25),
        "genuine_median": pct(genuine, 0.50),
        "genuine_min": min(genuine) if genuine else float("nan"),
        "impostor_n": len(impostor),
        "impostor_mean": statistics.fmean(impostor) if impostor else float("nan"),
        "impostor_p95": pct(impostor, 0.95),
        "impostor_p99": pct(impostor, 0.99),
        "impostor_max": max(impostor) if impostor else float("nan"),
        "hardest_impostor_mean": statistics.fmean(impostor_max) if impostor_max else float("nan"),
        "hardest_impostor_p95": pct(impostor_max, 0.95),
        "_genuine": genuine,
        "_impostor": impostor,
    }


def pairwise_calibration(refs: list[dict]) -> dict:
    """The metric that actually matches the job: a TWO-WAY forced choice.

    For every held-out-hearing trial, pit the true speaker against ONE random
    other enrolled speaker and record whether the margin (true - wrong) is
    positive, and how big. That distribution sets the refusal margin.
    """
    full = {}
    for p in refs:
        if p["clips"]:
            full[p["profile_id"]] = centroid([c["emb"] for c in p["clips"]])

    margins: list[float] = []
    wrong = 0
    for p in refs:
        hearings = {c["hearing_id"] for c in p["clips"]}
        if len(hearings) < 2:
            continue
        for h in hearings:
            held = [c["emb"] for c in p["clips"] if c["hearing_id"] == h]
            rest = [c["emb"] for c in p["clips"] if c["hearing_id"] != h]
            if not held or not rest:
                continue
            q = centroid(held)
            s_true = cosine(q, centroid(rest))
            for other_id, other_c in full.items():
                if other_id == p["profile_id"]:
                    continue
                m = s_true - cosine(q, other_c)
                margins.append(m)
                if m <= 0:
                    wrong += 1
    return {
        "pairs": len(margins),
        "wrong_winner": wrong,
        "accuracy": (len(margins) - wrong) / len(margins) if margins else float("nan"),
        "_margins": margins,
    }


# --------------------------------------------------------------------------
# cluster embedding
# --------------------------------------------------------------------------

def chunk_spans(utts: list[dict]) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for u in utts:
        s = u["start"] / 1000.0
        e = u["end"] / 1000.0
        while e - s >= MIN_CHUNK_SEC:
            stop = min(e, s + MAX_CHUNK_SEC)
            spans.append((s, stop))
            s = stop
    return spans


def cluster_embeddings(waveform, sr: int, utts: list[dict], classifier) -> list[list[float]]:
    out = []
    for s, e in chunk_spans(utts):
        emb = _extract_from_waveform(waveform, sr, s, e, classifier)
        if emb is not None:
            out.append(emb)
    return out


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def score_cluster(
    cl_embs: list[list[float]],
    candidates: list[tuple[str, dict]],
    *,
    exclude_hearings: set[str],
) -> dict:
    q = centroid(cl_embs)
    rows = []
    for name, prof in candidates:
        c, n, hs = ref_centroid(prof, exclude_hearings=exclude_hearings)
        if not c:
            rows.append(
                {"name": name, "sim": None, "n_clips": 0, "n_hearings": 0,
                 "per_chunk": [], "note": "no independent reference (all clips from test hearing)"}
            )
            continue
        per_chunk = [cosine(e, c) for e in cl_embs]
        rows.append(
            {
                "name": name,
                "sim": cosine(q, c),
                "n_clips": n,
                "n_hearings": len(hs),
                "per_chunk_mean": statistics.fmean(per_chunk),
                "per_chunk_min": min(per_chunk),
                "per_chunk_max": max(per_chunk),
                "per_chunk": per_chunk,
            }
        )
    scored = [r for r in rows if r["sim"] is not None]
    scored.sort(key=lambda r: r["sim"], reverse=True)
    margin = (scored[0]["sim"] - scored[1]["sim"]) if len(scored) > 1 else None
    return {"rows": rows, "ranked": scored, "margin": margin, "n_chunks": len(cl_embs)}


def verdict(res: dict, top_all: list, speech_sec: float) -> tuple[str, str]:
    """Apply the calibrated gate. Returns (decision, reason).

    Two ways to name a speaker in a closed two-way set:
      POSITIVE  the winner clears sim + margin + open-set rank 1;
      EXCLUSION only one candidate is scoreable and the other is ruled out
                below EXCLUDE_SIM, which names the remaining one by
                elimination. Weaker evidence, always flagged.
    Everything else refuses.
    """
    scored = res["ranked"]
    unscoreable = [r for r in res["rows"] if r["sim"] is None]
    if speech_sec < MIN_SPEECH_SEC:
        return "REFUSE", f"only {speech_sec:.0f}s of speech (need {MIN_SPEECH_SEC:.0f}s)"
    if not scored:
        return "REFUSE", "no candidate has an independent reference"

    if unscoreable and len(scored) == 1:
        loser = scored[0]
        if loser["sim"] < EXCLUDE_SIM:
            return (
                "EXCLUSION",
                f"{loser['name']} ruled out at {loser['sim']:+.3f} (< {EXCLUDE_SIM}); "
                f"{unscoreable[0]['name']} named by elimination, NOT confirmed by voice",
            )
        return "REFUSE", (
            f"{unscoreable[0]['name']} unscoreable and {loser['name']} not ruled out "
            f"({loser['sim']:+.3f})"
        )

    best = scored[0]
    if best["sim"] < ACCEPT_SIM:
        return "REFUSE", f"winner sim {best['sim']:.3f} < {ACCEPT_SIM}"
    if res["margin"] is not None and res["margin"] < ACCEPT_MARGIN:
        return "REFUSE", f"margin {res['margin']:+.3f} < {ACCEPT_MARGIN}"
    if top_all and top_all[0][1] != best["name"]:
        return "REFUSE", (
            f"winner is not #1 in the open set ({top_all[0][1]} scores "
            f"{top_all[0][0]:.3f} vs {best['sim']:.3f})"
        )
    return "ACCEPT", (
        f"{best['name']} at {best['sim']:.3f}, margin {res['margin']:+.3f}, "
        f"#1 of {len(top_all)} shown"
    )


def rank_all(cl_embs: list[list[float]], refs: list[dict], *, exclude_hearings: set[str], top=8):
    q = centroid(cl_embs)
    out = []
    for p in refs:
        c, n, _ = ref_centroid(p, exclude_hearings=exclude_hearings)
        if not c:
            continue
        out.append((cosine(q, c), p["legislator_id"] or p["external_speaker_id"], p["kind"], n))
    out.sort(reverse=True)
    return out[:top], out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def cmd_cache_refs(args):
    asyncio.run(_dump_refs(Path(args.out)))


def cmd_calibrate(args):
    refs = load_refs(Path(args.refs))
    c = calibrate(refs)
    p = pairwise_calibration(refs)
    print("=== population calibration (leave-one-hearing-out, on enrollment clips) ===")
    print(f"held-out trials              : {c['trials']}")
    print(f"genuine (same speaker, diff hearing) n={c['genuine_n']}")
    print(f"  mean {c['genuine_mean']:.3f}  median {c['genuine_median']:.3f}  "
          f"p25 {c['genuine_p25']:.3f}  p05 {c['genuine_p05']:.3f}  min {c['genuine_min']:.3f}")
    print(f"impostor (different speaker) n={c['impostor_n']}")
    print(f"  mean {c['impostor_mean']:.3f}  p95 {c['impostor_p95']:.3f}  "
          f"p99 {c['impostor_p99']:.3f}  max {c['impostor_max']:.3f}")
    print(f"  hardest-wrong-per-trial mean {c['hardest_impostor_mean']:.3f}  "
          f"p95 {c['hardest_impostor_p95']:.3f}")
    print()
    print("=== two-way forced choice (the actual task) ===")
    print(f"pairs {p['pairs']}  wrong winner {p['wrong_winner']}  accuracy {p['accuracy']:.4f}")
    ms = sorted(p["_margins"])
    for q_ in (0.001, 0.01, 0.05, 0.10, 0.25, 0.50):
        k = min(len(ms) - 1, int(round(q_ * (len(ms) - 1))))
        print(f"  margin p{q_*100:g}: {ms[k]:+.3f}")


def cmd_score(args):
    refs = load_refs(Path(args.refs))
    idx = by_legislator(refs)
    utt = json.loads(Path(args.transcript).read_text())
    exclude = set() if args.allow_leak else {args.hearing_id}

    classifier = _get_classifier()
    if classifier is None:
        raise SystemExit("ECAPA model unavailable (speechbrain not installed?)")
    tmp = Path(args.tmp_dir)
    audio = _download_audio(args.audio, tmp)
    print(f"audio: {audio} ({audio.stat().st_size/1e6:.1f} MB)")
    waveform, sr = _load_audio(str(audio))
    print(f"decoded: {waveform.shape[1]/sr/60:.1f} min @ {sr} Hz")

    by_cluster: dict[str, list[dict]] = {}
    for u in utt:
        by_cluster.setdefault(u["speaker"], []).append(u)

    results = {}
    for spec in args.case:
        cluster, ids = spec.split("=", 1)
        cand_ids = [x for x in ids.split(",") if x]
        if cluster not in by_cluster:
            print(f"!! cluster {cluster} not in transcript")
            continue
        cl_embs = cluster_embeddings(waveform, sr, by_cluster[cluster], classifier)
        speech = sum(u["end"] - u["start"] for u in by_cluster[cluster]) / 1000.0
        cands = []
        for lid in cand_ids:
            if lid not in idx:
                print(f"!! no voice profile for legislator {lid}")
                continue
            cands.append((lid, idx[lid]))
        res = score_cluster(cl_embs, cands, exclude_hearings=exclude)
        top, _all = rank_all(cl_embs, refs, exclude_hearings=exclude)
        results[cluster] = {"res": res, "speech_sec": speech, "top": top}

        print()
        print(f"--- cluster {cluster}: {len(by_cluster[cluster])} utts, "
              f"{speech:.0f}s speech, {res['n_chunks']} embedding windows ---")
        for r in res["rows"]:
            if r["sim"] is None:
                print(f"  {r['name']}  ---   {r['note']}")
            else:
                print(f"  {r['name']}  sim={r['sim']:.3f}  "
                      f"chunk mean={r['per_chunk_mean']:.3f} "
                      f"[{r['per_chunk_min']:.3f}..{r['per_chunk_max']:.3f}]  "
                      f"refs={r['n_clips']} clips / {r['n_hearings']} hearings")
        if res["margin"] is not None:
            print(f"  MARGIN {res['margin']:+.3f}  (winner {res['ranked'][0]['name']})")
        print(f"  open-set top-{len(top)} over all profiles:")
        for s, who, kind, n in top:
            print(f"     {s:.3f}  {kind:10s} {who}  ({n} clips)")
        dec, why = verdict(res, top, speech)
        results[cluster]["verdict"] = [dec, why]
        print(f"  >>> {dec}: {why}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {k: {"speech_sec": v["speech_sec"],
                 "verdict": v.get("verdict"),
                 "margin": v["res"]["margin"],
                 "rows": [{kk: vv for kk, vv in r.items() if kk != "per_chunk"}
                          for r in v["res"]["rows"]],
                 "top": [[s, w, k2, n] for s, w, k2, n in v["top"]]}
             for k, v in results.items()}, indent=2))
        print(f"\nwrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cache-refs", help="dump voice profiles + enrollment clips to JSON")
    c.add_argument("--out", default="refs.json")
    c.set_defaults(func=cmd_cache_refs)

    c = sub.add_parser("calibrate", help="genuine/impostor separation on the enrollment corpus")
    c.add_argument("--refs", default="refs.json")
    c.set_defaults(func=cmd_calibrate)

    c = sub.add_parser("score", help="score diarization clusters against candidate voiceprints")
    c.add_argument("--refs", default="refs.json")
    c.add_argument("--audio", required=True)
    c.add_argument("--transcript", required=True,
                   help="JSON array of utterances with speaker/start/end/text")
    c.add_argument("--hearing-id", required=True,
                   help="media DB hearing UUID; its enrollment clips are EXCLUDED (LOHO)")
    c.add_argument("--case", action="append", required=True,
                   help="CLUSTER=legislator_uuid[,legislator_uuid...] (repeatable)")
    c.add_argument("--allow-leak", action="store_true",
                   help="do NOT exclude the test hearing's clips (shows contamination size)")
    c.add_argument("--tmp-dir", default=os.environ.get("TMPDIR", "/tmp") + "/voice-tiebreak")
    c.add_argument("--out")
    c.set_defaults(func=cmd_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
