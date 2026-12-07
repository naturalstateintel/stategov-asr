"""Segment boundary repair planning (speakers/segment_repair.py), no database."""
from __future__ import annotations

from types import SimpleNamespace

from sqlalchemy.dialects import postgresql

from legtrack_media.speakers import segment_repair as sr
from tests.test_word_speakers import W, grid


def _words(a: int, b: int):
    return [{"text": f"w{k}", "start_ms": round(k * W * 1000), "end_ms": round((k + 1) * W * 1000),
             "confidence": 0.9} for k in range(a, b)]


def seg(idx, label, a, b, **kw):
    ws = _words(a, b)
    base = dict(idx=idx, diarization_label=label, start_ms=ws[0]["start_ms"], end_ms=ws[-1]["end_ms"],
                text=" ".join(w["text"] for w in ws), words=ws, source_method="unknown",
                text_corrections=None, evidence=None, legislator_id=None, external_speaker_id=None,
                confidence=None, id=idx + 100)
    base.update(kw)
    return SimpleNamespace(**base)


def hearing():
    # Truth: A to word 27, B to word 67, A after. B's segment starts with 3 of A's words.
    return [seg(0, "A", 0, 24), seg(1, "B", 24, 67), seg(2, "A", 67, 100)]


def test_plan_moves_head_words_into_own_piece():
    segs = hearing()
    plans, skipped, changes = sr.compute(segs, grid([27 * W, 67 * W], 100 * W + 1))
    assert len(changes) == 1
    assert len(plans) == 1 and plans[0].idx == 1
    p = plans[0].pieces
    assert [(x.w0, x.w1, x.label, x.moved) for x in p] == [(0, 3, "A", True), (3, 43, "B", False)]
    props = sr.proposals({s.idx: s for s in segs}, plans)
    assert props == [{
        "idx": 1, "from": "B", "to": "A", "side": "left",
        "start_ms": segs[1].start_ms, "end_ms": round(27 * W * 1000), "words": 3,
        "text": "w24 w25 w26", "votes": p[0].votes,
    }]
    assert skipped == {"text_mismatch": 0, "human": 0, "pseudo": 0}


def test_corrected_text_is_left_unsplit():
    segs = hearing()
    segs[1].text = segs[1].text.replace("w30", "Act 30")
    plans, skipped, _ = sr.compute(segs, grid([27 * W, 67 * W], 100 * W + 1))
    assert plans == [] and skipped["text_mismatch"] == 1
    segs = hearing()
    segs[1].text_corrections = {"applied": []}
    plans, skipped, _ = sr.compute(segs, grid([27 * W, 67 * W], 100 * W + 1))
    assert plans == [] and skipped["text_mismatch"] == 1


def test_human_segment_is_never_split():
    segs = hearing()
    segs[1].source_method = "manual"
    plans, skipped, _ = sr.compute(segs, grid([27 * W, 67 * W], 100 * W + 1))
    assert plans == [] and skipped["human"] == 1


def test_segment_without_words_is_a_barrier():
    segs = hearing()
    segs[0].words = None
    plans, _, _ = sr.compute(segs, grid([27 * W, 67 * W], 100 * W + 1))
    # The pseudo-word neighbour still links by voice, so the head moves.
    assert [p.idx for p in plans] == [1]


def test_piece_bounds_are_contiguous():
    segs = hearing()
    plans, _, _ = sr.compute(segs, grid([27 * W, 67 * W], 100 * W + 1))
    b = sr._bounds(segs[1], plans[0].pieces)
    assert b[0][0] == segs[1].start_ms and b[-1][1] == segs[1].end_ms
    assert b[0][1] == b[1][0] == round(27 * W * 1000)


def test_repair_piece_filter():
    assert sr.is_repair_piece({"segment_repair": {"v": 1}})
    assert not sr.is_repair_piece({"kind": "auto_attribute"}) and not sr.is_repair_piece(None)
    sql = str(sr.not_repair_piece().compile(dialect=postgresql.dialect()))
    assert "evidence IS NULL" in sql and "?" in sql
