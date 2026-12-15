"""Corroborate verbatim cues against a twin-excluded, quality-filtered library."""
from __future__ import annotations

import numpy as np

from .fusion import _G, FusionResult, mixed_guard, unit


def corroborate(tv, wins, result, entries, origins, cues, blocked, conflicts):
    """Return turn -> receipt. Never use the in-hearing gallery as a second signal."""
    if len(entries) < 2 or not cues:
        return {}
    gallery = _G({key: (v, "lib") for key, v in entries.items()})

    def match(v):
        scores = gallery @ v
        j = int(np.argmax(scores))
        return gallery.names[j], float(scores[j]), float(scores[j] - np.partition(scores, -2)[-2])

    # Check even intro anchors (exempt during ordinary fusion) and prospective
    # voice-only matches without mutating the ordinary shadow/live result.
    matches = {i: match(v) for i, v in tv.items() if i not in blocked and np.isfinite(v).all()}
    candidates = {i: result.named.get(i, m[0]) for i, m in matches.items() if m[1] >= .65}
    probe = FusionResult(candidates, dict.fromkeys(candidates, "verify"))
    drops = {i for i, *_ in mixed_guard(tv, wins, probe, {}, entries)}
    excluded = blocked | drops | conflicts
    clusters = {}
    for group in result.clusters:
        if len(group) < 2 or excluded.intersection(group) or any(i not in matches for i in group):
            continue
        votes = {result.named[i] for i in group if i in result.named}
        votes.update(c["key"] for i in group for c in cues.get(i, ()))
        key, score, margin = match(unit(np.mean([tv[i] for i in group], axis=0)))
        if votes == {key} and score >= .75 and margin >= .15:
            clusters.update(dict.fromkeys(group, (key, score, margin)))

    anchors, receipts = {}, {}
    for i, (key, score, margin) in matches.items():
        if i in excluded or result.named.get(i, key) != key or not origins.get(key):
            continue
        evidence = cues.get(i, [])
        if not evidence or any(c["key"] != key or c["cue_seg_idx"] in excluded for c in evidence):
            continue
        rule = "voice+cue"
        turn_score = score
        if score < .72 or margin < .15:
            if score < .65 or i not in clusters or clusters[i][0] != key:
                continue
            _, score, margin = clusters[i]
            rule = "cluster+cue"
        anchors.setdefault(key, i)
        receipts[i] = {**evidence[0], "rule": rule, "voice_lib_score": score,
                       "voice_lib_margin": margin, "voice_lib_hearings": origins[key],
                       "turn_score": turn_score, "corroborated_anchor_idx": i}

    for i, (key, score, margin) in matches.items():
        if (i in excluded or i in cues or key not in anchors or result.named.get(i, key) != key
                or score < .75 or margin < .15):
            continue
        receipts[i] = {**receipts[anchors[key]], "rule": "voice+anchor",
                       "voice_lib_score": score, "turn_score": score, "voice_lib_margin": margin}
    return receipts
