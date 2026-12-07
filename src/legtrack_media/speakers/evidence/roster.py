"""Shared roster matching for the evidence layer.

A purpose-built identity matcher (NOT entity_correction.resolve_against_sources,
which is a spelling corrector that returns None on an exact match). Scores a
spoken name against the roster with the shared `similarity` and the same
Tier-A-unique gate, so an exact name confirms identity and last-name collisions
stay ambiguous (and resolve to None).
"""
from __future__ import annotations

import re

from ...entity_correction import TIER_A_MIN, UNIQUE_MARGIN, similarity


def clean_name(raw: str) -> str | None:
    """Strip surrounding punctuation/whitespace from a captured name token."""
    if not raw:
        return None
    s = raw.strip().strip(".,;:'\"’")
    return s or None


def match_legislator(
    name: str, legislators: list[dict]
) -> tuple[str, str, float, float] | None:
    """Best UNIQUE roster match for `name`, or None.

    Returns (legislator_id, full_name, score, runner_up) only when the top match
    clears Tier A (>= 0.85) and beats the next distinct legislator by the unique
    margin (>= 0.10). Matches on full name and the last-name token, so a bare
    surname ('Flowers') resolves, but two legislators sharing a surname stay
    ambiguous and return None.
    """
    if not name:
        return None
    scored: list[tuple[float, str, str]] = []
    for leg in legislators:
        lid = leg.get("id")
        full = (leg.get("full_name") or "").strip()
        if not lid or not full:
            continue
        keys = [full]
        toks = full.split()
        if len(toks) > 1:
            keys.append(toks[-1])
        best = max(similarity(name, k) for k in keys)
        scored.append((best, str(lid), full))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score, top_id, top_full = scored[0]
    runner = scored[1][0] if len(scored) > 1 else 0.0
    if top_score >= TIER_A_MIN and (top_score - runner) >= UNIQUE_MARGIN:
        return top_id, top_full, top_score, runner
    return None
