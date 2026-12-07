"""Word-level speaker repair (speakers/word_speakers.py) on synthetic voice activity.

The segmentation model is replaced by a hand-built activity grid: speaker 0
talks until the true change, speaker 1 after it. Words are 0.45 s each with no
gaps, so only the voice can find the change, as with real ASR word times.
"""
from __future__ import annotations

import numpy as np

from legtrack_media.speakers.word_speakers import (
    CHUNK_S,
    FRAME_OFF_S,
    FRAME_STEP_S,
    LOCAL,
    Params,
    Segmentation,
    repair,
    text_cues,
)

W = 0.45
FRAMES = 589


def grid(changes: list[float], total_s: float) -> Segmentation:
    """Activity where the talker alternates 0, 1, 0, ... at each change time."""
    starts = np.arange(0, total_s - CHUNK_S + 1, 1.0)
    act = np.zeros((len(starts), FRAMES, 3), np.float16)
    for c, s in enumerate(starts):
        t = s + FRAME_OFF_S + np.arange(FRAMES) * FRAME_STEP_S
        who = np.searchsorted(np.asarray(changes), t, "right") % 2
        act[c, np.arange(FRAMES), who] = 1.0
    return Segmentation(starts, act)


def words(n: int):
    st = [k * W for k in range(n)]
    return st, [s + W for s in st], [f"w{k}" for k in range(n)]


def test_head_bleed_moves_to_previous_speaker():
    # Truth: A to word 27 (12.15 s), then B. Diarization put words 24-26 in B's segment.
    st, en, tx = words(67)
    labels = ["A"] * 24 + ["B"] * 43
    units = [0] * 24 + [1] * 43
    seg = grid([27 * W], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg)
    assert new == ["A"] * 27 + ["B"] * 40
    assert len(changes) == 1
    c = changes[0]
    assert (c.i0, c.i1, c.old, c.new, c.side) == (24, 27, "B", "A", "left")
    assert c.evidence["link"][0] >= 3 and c.evidence["own"][1] >= 3


def test_tail_bleed_moves_to_next_speaker():
    # Truth: A until word 40, B after. A's segment carries B's first 3 words.
    st, en, tx = words(70)
    labels = ["A"] * 43 + ["B"] * 27
    units = [0] * 43 + [1] * 27
    seg = grid([40 * W], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg)
    assert new == ["A"] * 40 + ["B"] * 30
    assert [(c.i0, c.i1, c.new, c.side) for c in changes] == [(40, 43, "B", "right")]


def test_two_word_bleed_is_left_alone():
    st, en, tx = words(67)
    labels = ["A"] * 25 + ["B"] * 42
    units = [0] * 25 + [1] * 42
    seg = grid([27 * W], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg)
    assert new == labels and changes == []


def test_whole_turn_is_not_relabelled():
    # A short turn with a different label but no own-label neighbour is
    # diarization's call, even when the voice sounds like the speaker before it.
    st, en, tx = words(60)
    labels = ["A"] * 20 + ["B"] * 4 + ["C"] * 36
    units = [0] * 20 + [1] * 4 + [2] * 36
    seg = grid([24 * W], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg)
    assert new == labels and changes == []


def test_long_span_needs_ecapa_agreement():
    # Six words = 2.7 s >= long_s: without voice vectors the span stays.
    st, en, tx = words(70)
    labels = ["A"] * 24 + ["B"] * 46
    units = [0] * 24 + [1] * 46
    seg = grid([30 * W], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg)
    assert changes == []
    cen = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
    new, changes = repair(st, en, tx, labels, units, seg,
                          embed=lambda ivs: np.array([[0.9, 0.1]] * len(ivs)), centroids=cen)
    assert new == ["A"] * 30 + ["B"] * 40
    assert changes[0].evidence["ecapa"] > 0
    # A vector closer to its own label keeps the span.
    new, changes = repair(st, en, tx, labels, units, seg,
                          embed=lambda ivs: np.array([[0.1, 0.9]] * len(ivs)), centroids=cen)
    assert changes == []


CEN = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}


def like(v):
    return lambda ivs: np.array([v] * len(ivs))


def tail_case(last: str = "end."):
    # Truth: A until word 40, B after; A's segment carries B's first 3 words.
    # Word 39 is the end of A's sentence, so LOCAL can cut there.
    st, en, tx = words(70)
    tx[39] = last
    labels = ["A"] * 43 + ["B"] * 27
    units = [0] * 43 + [1] * 27
    return st, en, tx, labels, units


def test_local_moves_at_a_sentence_end_with_voice_agreement():
    st, en, tx, labels, units = tail_case()
    seg = grid([40 * W], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg, embed=like([0.1, 0.9]), centroids=CEN, p=LOCAL)
    assert new == ["A"] * 40 + ["B"] * 30
    assert [(c.i0, c.i1, c.new, c.side) for c in changes] == [(40, 43, "B", "right")]
    # ECAPA on every span: a vector closer to its own label keeps it.
    new, changes = repair(st, en, tx, labels, units, seg, embed=like([0.9, 0.1]), centroids=CEN, p=LOCAL)
    assert changes == []


def test_local_never_cuts_mid_sentence():
    st, en, tx, labels, units = tail_case(last="and")
    seg = grid([40 * W], en[-1] + 1)
    _, changes = repair(st, en, tx, labels, units, seg, embed=like([0.1, 0.9]), centroids=CEN, p=LOCAL)
    assert changes == []


def test_local_needs_a_voice_change_at_the_cut():
    st, en, tx, labels, units = tail_case()
    seg = grid([], en[-1] + 1)
    _, changes = repair(st, en, tx, labels, units, seg, embed=like([0.1, 0.9]), centroids=CEN, p=LOCAL)
    assert changes == []


def test_question_is_not_moved_onto_its_answerer():
    st, en, tx, labels, units = tail_case()
    tx[42] = "right?"
    seg = grid([40 * W], en[-1] + 1)
    _, changes = repair(st, en, tx, labels, units, seg, embed=like([0.1, 0.9]), centroids=CEN, p=LOCAL)
    assert changes == []


def test_no_change_when_voice_is_constant():
    st, en, tx = words(60)
    labels = ["A"] * 30 + ["B"] * 30
    units = [0] * 30 + [1] * 30
    seg = grid([], en[-1] + 1)
    new, changes = repair(st, en, tx, labels, units, seg, p=Params())
    assert new == labels and changes == []


def test_text_cues():
    tx = ["Senator", "Smith,", "you're", "recognized.", "Thank", "you,", "Mr.", "Chair", "I", "rise"]
    st = np.arange(len(tx)) * W
    en = st + W
    cue = text_cues(tx, st, en, 0.3)
    assert cue[3]          # sentence end after "recognized."
    assert not cue[4]      # inside "Thank you, Mr. Chair"
    gap = en.copy()
    gap[8] -= 0.4          # a 0.4 s pause before "rise"
    assert text_cues(tx, st, gap, 0.3)[8]
    assert text_cues(["you", "are", "recognized", "thank", "you", "madam", "chair"],
                     st[:7], en[:7], 0.3)[2]
