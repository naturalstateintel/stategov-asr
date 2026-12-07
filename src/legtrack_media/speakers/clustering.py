"""Cluster pending review-queue items by voice similarity.

Diarization assigns SPEAKER_A/B/C labels per-file, so the same human
showing up across 30 hearings appears as 30 unrelated queue items. With
ECAPA embeddings preserved on each row (0005), we can cluster across
hearings: items whose centroid cosine similarity is above threshold are
almost certainly the same person.

Single-link agglomerative at 0.85. Brute-force pairwise — at ~604 items
that's <200k cosine ops in pure Python, well under a second.

For each cluster we also aggregate the worker's top-3 candidates across
all member items, so the operator sees "across 30 hearings, this voice
matched legislator X in 22 of them, legislator Y in 6" without having
to flip through each item separately.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID

from .profiles import cosine

DEFAULT_CLUSTER_THRESHOLD = 0.85


@dataclass(frozen=True)
class ClusterMember:
    item_id: int
    centroid: list[float]
    candidates: list[dict]  # worker's top-3, e.g. [{legislator_id, similarity}]


@dataclass(frozen=True)
class CandidateRollup:
    voice_profile_id: UUID
    support_count: int  # how many items in the cluster ranked this id in top-N
    max_similarity: float
    mean_similarity: float


@dataclass(frozen=True)
class Cluster:
    members: list[ClusterMember]
    centroid: list[float]  # mean of member centroids, L2-normed
    candidate_rollup: list[CandidateRollup]  # sorted desc by support_count


def cluster_members(
    members: list[ClusterMember],
    *,
    threshold: float = DEFAULT_CLUSTER_THRESHOLD,
) -> list[Cluster]:
    """Single-link agglomerative clustering by cosine similarity.

    Two members merge if cosine(a, b) >= threshold. Transitive: if A~B
    and B~C, all three end up in one cluster even when A and C alone
    fall short of threshold. That's appropriate here — voice drift
    across noisy hearings means the "same person" cluster won't be a
    tight ball.
    """
    if not members:
        return []

    parent = list(range(len(members)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    n = len(members)
    for i in range(n):
        for j in range(i + 1, n):
            if cosine(members[i].centroid, members[j].centroid) >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    clusters: list[Cluster] = []
    for indices in groups.values():
        group = [members[i] for i in indices]
        clusters.append(
            Cluster(
                members=group,
                centroid=_mean_centroid([m.centroid for m in group]),
                candidate_rollup=_rollup_candidates(group),
            )
        )

    # Largest clusters first — biggest leverage drains first.
    clusters.sort(key=lambda c: len(c.members), reverse=True)
    return clusters


def per_item_centroid(embeddings: list[list[float]]) -> list[float]:
    """Mean of the 1-10 ECAPA vectors persisted on a queue row, L2-normed."""
    return _mean_centroid(embeddings)


def _mean_centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        if len(v) != dim:
            continue
        for i in range(dim):
            acc[i] += v[i]
    n = len(vectors)
    mean = [x / n for x in acc]
    # L2-normalize so cosine in cluster_members matches profile-side math.
    norm_sq = sum(x * x for x in mean)
    if norm_sq == 0.0:
        return mean
    inv = norm_sq ** -0.5
    return [x * inv for x in mean]


def _rollup_candidates(members: list[ClusterMember]) -> list[CandidateRollup]:
    """Aggregate worker's top-N candidates across all cluster members.

    For each candidate voice_profile that appeared in any member's candidate
    list, count how many members ranked it (support_count), capture max
    and mean similarity. Sort by support_count desc, then max_similarity desc.

    Accepts both old-shape (`legislator_id`, pre-0006) and new-shape
    (`voice_profile_id`) candidate dicts for backwards compat across the
    migration cutover. After Railway redeploy + a worker run, all candidate
    dicts will be new-shape.
    """
    by_pid: dict[str, list[float]] = defaultdict(list)
    for m in members:
        for cand in m.candidates or []:
            if not isinstance(cand, dict):
                continue
            pid = cand.get("voice_profile_id") or cand.get("legislator_id")
            sim = cand.get("similarity")
            if not pid or sim is None:
                continue
            by_pid[str(pid)].append(float(sim))

    rollups: list[CandidateRollup] = []
    for pid_str, sims in by_pid.items():
        try:
            pid = UUID(pid_str)
        except ValueError:
            continue
        rollups.append(
            CandidateRollup(
                voice_profile_id=pid,
                support_count=len(sims),
                max_similarity=max(sims),
                mean_similarity=sum(sims) / len(sims),
            )
        )
    rollups.sort(
        key=lambda r: (r.support_count, r.max_similarity), reverse=True
    )
    return rollups
