"""Conservative, non-recursive diarization inheritance after fusion."""
from collections import defaultdict

import numpy as np

from .fusion import _best, unit
from .tiers import AUTO


def inherit_short(turns, rows, tv, entries, blocked, dropped, signals):
    named = {r["segment_idx"]: r for r in rows}
    labels = defaultdict(list)
    for pos, s in enumerate(turns):
        label = (getattr(s, "diarization_label", None) or "").strip()
        if label and label.casefold() != "unidentified speaker":
            labels[label].append((pos, s))
    for group in labels.values():
        if any(s.idx in dropped for _, s in group):
            continue
        sources = [(p, s) for p, s in group if s.idx in named]
        keys = {named[s.idx]["identity_key"] for _, s in sources}
        if len(keys) != 1:
            continue
        key = next(iter(keys))
        if any(s.source_method in ("mixed", "manual") and
               (not getattr(s, "legislator_id", None) or key != f"leg:{s.legislator_id}") for _, s in group):
            continue
        sources = [(p, s) for p, s in sources if named[s.idx]["tier"] == AUTO]
        if len(sources) < 2 and sum(s.end_ms - s.start_ms for _, s in sources) < 10000:
            continue
        template = named[sources[0][1].idx].copy()
        template.pop("verification", None)
        voices = [tv[s.idx] for _, s in sources if s.idx in tv]
        centroid = unit(np.mean(voices, 0)) if voices else None
        pure_chair = len(sources) >= 3 and any(named[t.idx]["method"] == "chair" for _, t in sources)
        for pos, s in group:
            i, duration = s.idx, s.end_ms - s.start_ms
            if (i in named or i in blocked or not 0 < duration < 3000 or not (s.text or "").strip()
                    or signals.get(i, {}).get("conflict") or signals.get(i, {}).get("text") not in (None, "", key)):
                continue
            if not (pure_chair or sources[0][0] < pos < sources[-1][0] or any(
                    abs(pos - p) <= 2 or max(s.start_ms - t.end_ms, t.start_ms - s.end_ms) <= 60000
                    for p, t in sources)):
                continue
            score = None
            if duration >= 1500:
                if i not in tv or centroid is None:
                    continue
                score = float(centroid @ tv[i])
                if not np.isfinite(score) or score < .5 or any(k != key and _best(v, tv[i]) > score for k, v in entries.items()):
                    continue
            rows.append({**template, "segment_idx": i, "method": "short-inherit", "score": score, "tier": AUTO})
