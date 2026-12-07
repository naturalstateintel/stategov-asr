"""Voice profile math — centroids + cosine similarity + match.

NumPy-free (math stdlib) to keep the runtime lean. At <1K vectors,
brute-force cosine is plenty fast; see
`docs/v1-lessons.md` and v1's voice-db decision doc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

DEFAULT_SIMILARITY_THRESHOLD = 0.75

# Bump when the embedding model or matching math changes — stamped onto every
# attribution so a later rollback/re-derive knows what produced a segment.
MODEL_VERSION = "ecapa-voxceleb-1"


def attribution_evidence(
    profile_id: UUID,
    similarity: float,
    *,
    model_version: str = MODEL_VERSION,
    matched_at: str | None = None,
) -> dict:
    """Provenance envelope stamped on `transcript_segments.evidence` for every
    `voice_match`. Records WHICH profile produced the attribution so a later
    per-identity rollback can find (and re-derive) exactly its segments via the
    `evidence->>'voice_profile_id'` index — without a full re-match.
    """
    return {
        "voice_profile_id": str(profile_id),
        "similarity": round(float(similarity), 4),
        "model_version": model_version,
        "matched_at": matched_at or datetime.now(timezone.utc).isoformat(),
    }


@dataclass(frozen=True)
class Match:
    legislator_id: UUID
    similarity: float


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def l2_normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    if n == 0.0:
        return list(vec)
    return [x / n for x in vec]


def centroid(embeddings: list[list[float]]) -> list[float]:
    """Mean of input vectors, then L2-normalize."""
    if not embeddings:
        return []
    dim = len(embeddings[0])
    mean = [0.0] * dim
    for emb in embeddings:
        for i in range(dim):
            mean[i] += emb[i]
    n = len(embeddings)
    mean = [x / n for x in mean]
    return l2_normalize(mean)


def best_match(
    query: list[float],
    profiles: list[tuple[UUID, list[float]]],
    *,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    margin: float = 0.0,
) -> Match | None:
    """Return the highest-similarity match at or above threshold; else None.

    `margin` is a runner-up ambiguity gate: when > 0, the top match must beat the
    NEXT-best profile by at least `margin` cosine — otherwise the two are too close
    to tell apart and we return None (leave the label for human review). Each
    profile is one centroid per identity, so the runner-up is a genuinely different
    speaker. margin=0.0 (the default) disables the gate and preserves the original
    "nearest above threshold wins" behavior the ingest matcher relies on.
    """
    if not query or not profiles:
        return None
    # Stable sort: ties keep input order, so the first profile wins a tie exactly
    # as the original single-pass `sim > best` did.
    scored = sorted(
        (Match(legislator_id=lid, similarity=cosine(query, c)) for lid, c in profiles),
        key=lambda m: m.similarity,
        reverse=True,
    )
    best = scored[0]
    if best.similarity < threshold:
        return None
    if margin > 0.0 and len(scored) > 1 and best.similarity - scored[1].similarity < margin:
        return None
    return best


def top_matches(
    query: list[float],
    profiles: list[tuple[UUID, list[float]]],
    *,
    n: int = 5,
) -> list[Match]:
    """Top-N matches by similarity, descending. No threshold filter — used for
    candidate suggestions on review-queue items where the operator picks."""
    if not query or not profiles:
        return []
    scored = [
        Match(legislator_id=lid, similarity=cosine(query, c))
        for lid, c in profiles
    ]
    scored.sort(key=lambda m: m.similarity, reverse=True)
    return scored[:n]
