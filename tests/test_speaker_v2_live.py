"""Speaker-ID v2 live writer: what it may write (pure parts; the DB round trip is
in test_speaker_v2_run.py)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from legtrack_media.speakers.v2.backfill import worker_busy
from legtrack_media.speakers.v2.live import CANDIDATE_SOURCE, label_candidates, plan_writes

LEG = "11111111-1111-1111-1111-111111111111"


def row(idx, key, tier, score=0.8, method="ccen-lib", name="Jane Tucker", leg=LEG):
    return {"segment_idx": idx, "identity_key": key, "display_name": name, "legislator_id": leg,
            "method": method, "score": score, "tier": tier}


def test_only_auto_tier_names_on_unknown_or_earlier_v2_segments_are_written():
    rows = [row(0, "leg:a", "auto"), row(1, "leg:a", "suggest"), row(2, "leg:a", "auto"),
            row(3, "leg:a", "auto"), row(4, "leg:a", "auto"), row(5, "leg:a", "auto"), row(6, "leg:a", "auto")]
    methods = {0: "unknown", 1: "unknown", 2: "manual", 3: "mixed", 4: "voice_match", 5: "speaker_v2"}
    assert [r["segment_idx"] for r in plan_writes(rows, methods)] == [0, 5]


def test_replace_v1_also_writes_over_v1_names_but_never_human_ones():
    rows = [row(i, "leg:a", "auto") for i in range(6)] + [row(6, "leg:a", "suggest")]
    methods = {0: "unknown", 1: "manual", 2: "mixed", 3: "voice_match", 4: "evidence", 5: "speaker_v2",
               6: "voice_match"}
    assert [r["segment_idx"] for r in plan_writes(rows, methods, replace_v1=True)] == [0, 3, 4, 5]
    # a plain re-run keeps an earlier reset (3), and widens to no other v1 name (4)
    assert [r["segment_idx"] for r in plan_writes(rows, methods, replaced_before={1, 3})] == [0, 3, 5]


def test_a_label_gets_the_identity_holding_most_of_its_named_time():
    rows = [row(0, "leg:a", "auto"), row(1, "leg:a", "suggest", score=0.6),
            row(2, "ext:paula stone", "suggest", score=None, method="weak-text", name="Paula Stone", leg=None),
            row(3, "leg:a", "auto"), row(4, "ext:paula stone", "auto", name="Paula Stone", leg=None)]
    labels = {0: "A", 1: "A", 2: "B", 3: "C", 4: "C"}
    ms = {0: 4000, 1: 4000, 2: 9000, 3: 5000, 4: 5000}
    c = label_candidates(rows, labels, ms)
    assert c["A"]["source"] == CANDIDATE_SOURCE and c["A"]["legislator_id"] == LEG
    assert c["A"]["tier"] == "auto" and c["A"]["similarity"] == 0.7
    assert c["B"] == {"source": CANDIDATE_SOURCE, "name": "Paula Stone", "tier": "suggest",
                      "reasons": ["Speaker ID v2 (weak-text): 100% of this voice's named time"]}
    assert c["C"]["name"] in ("Jane Tucker", "Paula Stone")  # a tie still clears half


def test_no_candidate_when_no_identity_holds_half():
    rows = [row(0, "leg:a", "auto"), row(1, "leg:b", "auto"), row(2, "leg:c", "auto")]
    assert label_candidates(rows, {0: "A", 1: "A", 2: "A"}, {0: 3000, 1: 3000, 2: 3000}) == {}


def test_live_backfill_leaves_hearings_the_worker_may_be_on():
    now = datetime(2026, 10, 21, 12, tzinfo=UTC)
    old = now - timedelta(hours=3)

    def h(status="matched", at=old, ran=None):
        return SimpleNamespace(ingest_status=status, ingest_status_at=at,
                               post_processing_flags={"speaker_v2": {"run_at": ran.isoformat()}} if ran else {})

    assert worker_busy(h(), now) is None
    assert worker_busy(h(status="reviewed"), now) is None
    assert "ingest_status" in worker_busy(h(status="downloaded"), now)
    assert worker_busy(h(at=now - timedelta(minutes=20)), now)
    assert worker_busy(h(ran=now - timedelta(minutes=20)), now)
    assert worker_busy(h(ran=old), now) is None
