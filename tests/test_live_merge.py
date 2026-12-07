"""live_merge: live words on the recording's clock, ASR only where live missed, and the gate."""
from __future__ import annotations

import random

from legtrack_media import live_merge as lm

STEP = 0.4  # one word every 0.4 s
VOCAB = [f"w{i}" for i in range(300)]


def recording(seconds: float, seed: int = 1) -> list[tuple[float, float, str, float]]:
    rng = random.Random(seed)
    return [(round(i * STEP, 3), round(i * STEP + 0.3, 3), " " + rng.choice(VOCAB), 0.9)
            for i in range(int(seconds / STEP))]


def hearer(truth):
    calls = []

    def hear(a, b):
        calls.append((a, b))
        words = [w for w in truth if a <= w[0] < b]
        return [{"start": words[0][0], "end": words[-1][1], "text": "", "words": words}] if words else []
    return hear, calls


def live_turns(truth, connection, start_s, end_s, offset_s, *, timed=True, noise=None, per_turn=20):
    """Final turns a live connection heard of truth[start_s, end_s), on a clock offset_s behind."""
    words = [w for w in truth if start_s <= w[0] < end_s]
    turns = []
    for i in range(0, len(words), per_turn):
        chunk = words[i:i + per_turn]
        texts = [noise(w[2].strip()) if noise else w[2].strip() for w in chunk]
        turn = {"connection_id": connection, "text": " ".join(texts),
                "start_ms": round((chunk[0][0] - offset_s) * 1000), "end_ms": round((chunk[-1][1] - offset_s) * 1000)}
        if timed:
            turn["words"] = [{"text": t, "start_ms": round((w[0] - offset_s) * 1000),
                              "end_ms": round((w[1] - offset_s) * 1000), "confidence": 0.95}
                             for t, w in zip(texts, chunk, strict=True)]
        turns.append(turn)
    return turns


def test_late_start_and_a_dropout_are_filled_and_each_connection_gets_its_own_offset():
    truth = recording(3600)
    # Live joined 300 s in, lost the stream 1500-1530 s, and its second connection's clock
    # runs 20 s behind the first (the reconnect wait it did not hear).
    turns = live_turns(truth, "a", 300, 1500, 300) + live_turns(truth, "b", 1530, 3600, 280)
    hear, calls = hearer(truth)

    rows, report = lm.place(turns, hear, 3600)

    assert report["gate"]["passed"], report["gate"]
    assert report["connections"]["a"]["offset_s"] == 300
    assert report["connections"]["b"]["offset_s"] == 280
    assert [[round(a), round(b)] for a, b in report["gaps"]] == [[0, 300], [1500, 1530]]
    got = sorted((w[0], w[2]) for r in rows for w in r["words"])
    assert got == [(w[0], w[2]) for w in truth]
    assert {r["source"] for r in rows if r["start"] < 300} == {"asr"}
    assert {r["source"] for r in rows if 400 < r["start"] < 1400} == {"live"}
    # Only probes and the two gaps were heard: well under the whole recording.
    assert sum(b - a for a, b in calls) < 0.3 * 3600


def test_untimed_live_words_are_spread_across_their_turn():
    truth = recording(1800, seed=2)
    _, report = lm.place(live_turns(truth, "a", 0, 1800, 100, timed=False), hearer(truth)[0], 1800)
    assert report["gate"]["passed"], report["gate"]
    assert abs(report["connections"]["a"]["offset_s"] - 100) < 1


def test_garbled_live_text_fails_the_gate_and_hears_no_gaps():
    truth = recording(3600, seed=3)
    rng = random.Random(4)
    turns = live_turns(truth, "a", 300, 3600, 300, noise=lambda w: w if rng.random() < 0.7 else "zz")
    hear, calls = hearer(truth)

    rows, report = lm.place(turns, hear, 3600)

    assert report["connections"]["a"]["placed"]
    assert not report["gate"]["passed"]
    assert "agreed" in report["gate"]["reason"]
    assert [r for r in rows if r["source"] == "asr"] == []
    assert all(b - a <= lm.PROBE_S for a, b in calls)


def test_a_live_capture_of_another_hearing_is_not_placed():
    truth = recording(1800, seed=5)
    other = recording(1800, seed=6)
    _, report = lm.place(live_turns(other, "a", 0, 1800, 0), hearer(truth)[0], 1800)
    assert report["gate"] == {"passed": False, "reason": "No live connection could be placed on the recording."}


def test_a_reconnect_that_replays_audio_keeps_each_word_once():
    truth = recording(1800, seed=7)
    turns = live_turns(truth, "a", 0, 1000, 50) + live_turns(truth, "b", 960, 1800, 40)
    rows, report = lm.place(turns, hearer(truth)[0], 1800)
    assert report["gate"]["passed"]
    starts = [w[0] for r in rows for w in r["words"]]
    assert len(starts) == len(set(starts)) == len(truth)


def test_formatted_text_keeps_its_spelling_and_takes_matching_word_times():
    turn = {"connection_id": "a", "text": "Senator Smith, H.B. 1001 passes.", "start_ms": 0, "end_ms": 4000,
            "words": [{"text": "senator", "start_ms": 0, "end_ms": 500}, {"text": "smith", "start_ms": 600, "end_ms": 900},
                      {"text": "hb", "start_ms": 1000, "end_ms": 1400}, {"text": "1001", "start_ms": 1500, "end_ms": 2500},
                      {"text": "passes", "start_ms": 3000, "end_ms": 3500}]}
    words = lm._turn_words(turn)
    assert [w[2] for w in words] == [" Senator", " Smith,", " H.B.", " 1001", " passes."]
    assert [w[0] for w in words] == [0.0, 0.6, 0.9, 1.5, 3.0]  # "H.B." sits between its timed neighbours
