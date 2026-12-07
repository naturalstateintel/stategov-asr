"""Story 1.4, the half of the guard that runs with NO database.

This repo has no CI and the default `uv run pytest` has no
`MEDIA_TEST_DATABASE_URL`, so everything in `test_transcript_regression_db.py`
skips on a normal run. A regression guard that is invisible in the normal run is
a guard nobody will notice rotting, so the two checks that need no Postgres live
here and always execute:

1. the committed pre-epic baseline artifact is present, parseable, non-empty and
   really names `c5cf164` — if it is ever lost or truncated, the DB comparison
   would skip or explode for an unrelated-looking reason, and this says so
   plainly instead;
2. the artifact is STRUCTURALLY pre-epic — identity keys present on segments,
   turns and search hits, story 1.2's envelope fields absent, a real resolved
   speaker name on a public turn. The `source_revision` string is free text
   somebody typed; this is the part a capture regenerated at HEAD cannot fake,
   and without it a mislabelled baseline would pass every default-run test;
3. `group_into_turns` joins segment text without losing or inventing characters,
   which is the one piece of verbatim fidelity that is pure and needs no I/O.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.regression.capture_public_payloads import (
    CAPTURE_KEYS,
    SEG_A0,
    SEG_A1,
    SEG_A2,
    SEG_A3,
)

BASELINE_PATH = Path(__file__).parent / "regression" / "baseline-c5cf164.json"
REGENERATE = (
    "Regenerate it with the procedure in the docstring of "
    "tests/regression/capture_public_payloads.py — it must be a REAL capture "
    "from a checkout of the pre-epic revision, never hand-written."
)


def _baseline() -> dict:
    assert BASELINE_PATH.exists(), f"missing baseline artifact {BASELINE_PATH}. {REGENERATE}"
    try:
        art = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        # A truncated, re-encoded or unreadable artifact must produce the
        # explanatory message this module's docstring promises, not an opaque
        # traceback from three frames further in. `pytest.fail` raises, so
        # nothing below runs — but it is spelled as a `return` so `art` is not
        # a possibly-unbound name to a reader or a linter.
        return pytest.fail(f"baseline artifact could not be read as JSON ({exc!r}). {REGENERATE}")
    assert isinstance(art, dict), (
        f"baseline artifact is {type(art).__name__}, not an object. {REGENERATE}"
    )
    # Every header key the tests below index into, checked HERE so a hand-made
    # or future-harness artifact produces this module's explanatory message
    # rather than a bare KeyError/AttributeError three frames away — which is
    # what the docstring promises and what a stripped-down artifact used to get.
    for key, typ in (
        ("payloads", dict),
        ("source_revision", str),
        ("captured_by", str),
        ("procedure", str),
    ):
        assert key in art, f"baseline artifact has no {key!r} key. {REGENERATE}"
        assert isinstance(art[key], typ), (
            f"baseline artifact key {key!r} is {type(art[key]).__name__}, "
            f"not {typ.__name__}. {REGENERATE}"
        )
    assert art["payloads"], f"baseline artifact has empty 'payloads'. {REGENERATE}"
    # The capture keys too, for the same reason: every test below (and the DB
    # module's `baseline` fixture) indexes `payloads["transcript_raw"]` and
    # friends directly, so an artifact captured by an older or narrower harness
    # would raise a bare KeyError instead of the regeneration pointer.
    assert set(art["payloads"]) == set(CAPTURE_KEYS), (
        f"baseline artifact payload keys are {sorted(art['payloads'])}, expected "
        f"{sorted(CAPTURE_KEYS)}. {REGENERATE}"
    )
    return art


def test_baseline_artifact_names_its_source_revision():
    """The artifact's whole value is being a capture of a SPECIFIC earlier
    revision. An artifact that does not say which one is indistinguishable from
    one somebody regenerated at HEAD, which would make the comparison
    self-confirming."""
    art = _baseline()
    assert art["source_revision"] == "c5cf164"
    assert art["captured_by"].endswith("capture_public_payloads.py")
    assert "REAL capture" in art["procedure"]


def test_baseline_artifact_is_structurally_pre_epic():
    """A revision string is free text. This is the check that cannot be faked.

    `test_baseline_artifact_names_its_source_revision` only compares an env var
    somebody typed, and the one test that would catch a mislabelled artifact
    lives in the DB-gated module, which skips on a default run. So assert the
    SHAPE that only a pre-epic capture can have: identity keys present on every
    kind of speech unit, no story-1.2 envelope fields, and a real resolved
    speaker name. A capture taken at HEAD fails every clause below.
    """
    # Imported rather than restated so the permitted delta has exactly one
    # definition; importing the DB module does not run its (skipped) tests.
    from tests.test_transcript_regression_db import (
        ALLOWED_ENVELOPE_ADDITIONS,
        ALLOWED_SPEECH_UNIT_REMOVALS,
    )

    payloads = _baseline()["payloads"]

    # 1. Identity is PRESENT on every kind of speech unit. Epic 1 removed these
    #    from segments, turns and search hits alike, so a HEAD capture has none.
    for unit in payloads["transcript_raw"]["segments"]:
        assert "legislator_name" in unit, (
            f"segment {unit['idx']} has no legislator_name. {REGENERATE}"
        )
        assert "source_method" in unit, f"segment {unit['idx']} has no source_method. {REGENERATE}"
    for turn in payloads["transcript_turns"]["turns"]:
        assert "legislator_name" in turn, REGENERATE
        assert "source_method" in turn, REGENERATE
    for hit in payloads["search_budget"]["hits"]:
        assert "legislator_name" in hit, REGENERATE

    # 2. The pre-epic segment carried ALL six keys the allowlist permits to go.
    assert set(payloads["transcript_raw"]["segments"][0]) >= ALLOWED_SPEECH_UNIT_REMOVALS

    # 3. Story 1.2's envelope additions do NOT exist yet.
    assert not ALLOWED_ENVELOPE_ADDITIONS & set(payloads["transcript_raw"]), REGENERATE
    assert not ALLOWED_ENVELOPE_ADDITIONS & set(payloads["transcript_turns"]), REGENERATE

    # 4. And identity was really RESOLVED, not just a nullable column: the
    #    external speaker's name printed on a public turn. That is the concrete
    #    thing the epic exists to stop, and no HEAD capture can produce it.
    assert payloads["transcript_turns"]["turns"][1]["speaker_display_name"] == "Steve Unger", (
        f"baseline does not carry the resolved public speaker name. {REGENERATE}"
    )


def test_baseline_artifact_has_every_captured_payload():
    art = _baseline()
    payloads = art["payloads"]
    assert set(payloads) == set(CAPTURE_KEYS), sorted(payloads)
    # Non-empty, not just present: a capture of an empty seed would compare
    # equal to anything and prove nothing.
    assert payloads["transcript_raw"]["segment_count"] == 4
    assert len(payloads["transcript_raw"]["segments"]) == 4
    assert len(payloads["transcript_turns"]["turns"]) == 2
    for key in ("search_budget", "search_budget_upper", "search_percent", "search_underscore"):
        assert payloads[key]["hits"], f"{key} captured no hits"
    # The undated hearing's hit is in the artifact, and LAST — so the baseline
    # itself records the `NULLS LAST` position the DB comparison then enforces.
    budget = payloads["search_budget"]["hits"]
    assert [h["hearing_date"] for h in budget] == ["2026-03-30", "2026-03-30", "2026-02-10", None]


def test_baseline_carries_the_hostile_text_verbatim():
    """The seed's whole job is to be hard to serve unchanged. If the artifact
    does not actually contain the awkward strings, the DB comparison is
    comparing two easy payloads and the story's claim is untested."""
    texts = [s["text"] for s in _baseline()["payloads"]["transcript_raw"]["segments"]]
    assert texts == [SEG_A0, SEG_A1, SEG_A2, SEG_A3]
    # Spelled out so a well-meaning edit to the seed that drops a hazard is
    # caught here rather than silently weakening the guard.
    assert texts[0] != texts[0].strip(), "lost the edge-whitespace case"
    assert "—" in texts[0], "lost the em dash case"
    assert "Clarke Tucker" in texts[0], "lost the self-naming case"
    assert "“" in texts[1] and "”" in texts[1], "lost the curly-quote case"
    assert "\n" in texts[1], "lost the embedded-newline case"
    assert "_" in texts[1], "lost the LIKE underscore case"
    assert "%" in texts[2], "lost the LIKE percent case"
    assert "naïve" in texts[2] and "日本語" in texts[3], "lost the non-ASCII case"


def test_group_into_turns_joins_text_without_losing_characters():
    """Pure turn-text fidelity, no DB.

    The grouper's documented transform is exactly two things: `.strip()` each
    utterance, then join with a single space. Anything else — a dropped
    character, a normalised quote, a collapsed newline, a swallowed em dash — is
    a verbatim regression. Asserted as a constructed expectation rather than a
    literal so the test says WHICH transform it permits.
    """
    from legtrack_media.speakers.turns import group_into_turns

    segs = [
        {
            "idx": 0,
            "start_ms": 0,
            "end_ms": 4_000,
            "text": SEG_A0,
            "diarization_label": "A",
            "source_method": "voice_match",
        },
        {
            "idx": 1,
            "start_ms": 4_000,
            "end_ms": 8_000,
            "text": SEG_A1,
            "diarization_label": "A",
            "source_method": "voice_match",
        },
    ]
    turns = group_into_turns(segs)
    assert len(turns) == 1
    assert turns[0].text == f"{SEG_A0.strip()} {SEG_A1.strip()}"
    assert turns[0].utterance_count == 2
    # The span is the members' outer bounds — a turn must never invent a
    # timestamp its segments do not support.
    assert (turns[0].start_ms, turns[0].end_ms) == (0, 8_000)
    assert (turns[0].seg_start_idx, turns[0].seg_end_idx) == (0, 1)


def test_group_into_turns_preserves_every_hostile_character():
    """Character-level restatement of the above: every non-whitespace character
    of every member survives, in order. Catches a future 'tidy up the text'
    change that keeps the length but rewrites a quote or a dash."""
    from legtrack_media.speakers.turns import group_into_turns

    segs = [
        {
            "idx": i,
            "start_ms": i * 1_000,
            "end_ms": (i + 1) * 1_000,
            "text": t,
            "diarization_label": "A",
            "source_method": "unknown",
        }
        for i, t in enumerate([SEG_A0, SEG_A1, SEG_A2, SEG_A3])
    ]
    (turn,) = group_into_turns(segs)

    def _dense(s: str) -> str:
        """Every non-whitespace character, in order. Whitespace is the only
        thing the grouper is allowed to touch (it strips ends and joins with a
        space), so comparing on this is comparing on everything else."""
        return "".join(s.split())

    assert _dense(turn.text) == _dense(SEG_A0 + SEG_A1 + SEG_A2 + SEG_A3)
    # And the whitespace transform itself is the documented one, not a
    # free-for-all: strip each, join with exactly one space.
    expected = " ".join(t.strip() for t in (SEG_A0, SEG_A1, SEG_A2, SEG_A3))
    assert turn.text == expected
