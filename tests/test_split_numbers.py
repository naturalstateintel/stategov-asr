"""Split-number repair for local transcripts, and the transcriber's word-piece join."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from legtrack_media.split_numbers import KINDS, join_text, join_words, plan_segment


def _w(t: str, a: int, b: int, c: float = 0.9) -> dict:
    return {"text": t, "start_ms": a, "end_ms": b, "confidence": c}


def test_join_text_only_drops_the_space_inside_a_number():
    assert join_text("It was $104 ,026 and $1 .1 million, or 27 %.") == "It was $104,026 and $1.1 million, or 27%."
    assert join_text("Items 1, 2 and 3. Then 4 , 5 and . 6") == "Items 1, 2 and 3. Then 4 , 5 and . 6"
    assert join_text("$2 ,880 ,829.") == "$2,880,829."


def test_join_words_merges_the_matching_pieces():
    words = [_w("$104", 0, 100, 0.9), _w(",026", 100, 200, 0.7), _w("and", 200, 300), _w("27", 300, 400),
             _w("%.", 400, 500, 0.8)]
    assert join_words(words) == [_w("$104,026", 0, 200, 0.7), _w("and", 200, 300), _w("27%.", 300, 500, 0.8)]


def test_words_kind_joins_hyphen_apostrophe_and_ampersand_pieces():
    words_split = KINDS["words"][0]
    assert join_text("a two -year plan, ma 'am, from DF &A - and 27 %", words_split) == \
        "a two-year plan, ma'am, from DF&A - and 27 %"
    outcome, change = plan_segment(_seg("No, ma 'am.", [_w("No,", 0, 1), _w("ma", 1, 2), _w("'am.", 2, 3)]),
                                   words_split)
    assert outcome == "repair" and [w["text"] for w in change["new_words"]] == ["No,", "ma'am."]


def _seg(text: str, words, corrections=None) -> dict:
    return {"id": 1, "hearing_id": "h", "idx": 4, "text": text, "words": words, "text_corrections": corrections}


def test_plan_segment_repairs_text_and_words_together():
    outcome, change = plan_segment(_seg("It is 27 % now.", [_w("It", 0, 1), _w("is", 1, 2), _w("27", 2, 3),
                                                             _w("%", 3, 4), _w("now.", 4, 5)]))
    assert outcome == "repair"
    assert change["new_text"] == "It is 27% now."
    assert [w["text"] for w in change["new_words"]] == ["It", "is", "27%", "now."]
    assert change["old_text"] == "It is 27 % now."


def test_plan_segment_never_touches_corrected_or_edited_text():
    words = [_w("27", 0, 1), _w("%", 1, 2)]
    assert plan_segment(_seg("27 %", words, corrections={"raw_text": "27 %"})) == ("skip_text_corrections", None)
    assert plan_segment(_seg("about 27 %", words)) == ("skip_words_differ", None)
    assert plan_segment(_seg("no numbers here", words)) == ("clean", None)


def test_plan_segment_without_words_repairs_text_only():
    outcome, change = plan_segment(_seg("$1 .1 million", None))
    assert outcome == "repair" and change["new_text"] == "$1.1 million" and change["new_words"] is None


def _transcribe_turns():
    path = Path(__file__).resolve().parents[1] / "scripts" / "local_asr" / "transcribe_turns.py"
    spec = importlib.util.spec_from_file_location("transcribe_turns", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_transcriber_glues_pieces_without_a_leading_space():
    t = _transcribe_turns()
    ws = [(0.0, 0.5, " $104", 0.9), (0.5, 0.9, ",026", 0.6), (0.9, 1.2, " and", 0.99), (1.2, 1.4, " ma", 0.9),
          (1.4, 1.6, "'am.", 0.8), (1.6, 2.0, " 27", 0.9), (2.0, 2.1, "%", 0.95)]
    assert t.join_pieces(ws) == [(0.0, 0.9, " $104,026", 0.6), (0.9, 1.2, " and", 0.99), (1.2, 1.6, " ma'am.", 0.8),
                                 (1.6, 2.1, " 27%", 0.9)]
    utts, _ = t.utterances([(0.0, 2.1, t.join_pieces(ws))], {0: 1})
    assert utts[0]["text"] == "$104,026 and ma'am. 27%"


def test_thousands_kind_commas_one_number_and_leaves_ids_alone():
    from legtrack_media.split_numbers import comma_text, plan_thousands, thousands_spaces
    s = "leaves a balance of 551 000 going in 27, and they've received 17 800"
    assert comma_text(s, thousands_spaces(s)) == "leaves a balance of 551,000 going in 27, and they've received 17,800"
    assert comma_text("roughly 108 155 000 plus a year", thousands_spaces("roughly 108 155 000 plus a year")) == \
        "roughly 108,155,000 plus a year"
    s = "on page 337 is the uh summary 28 000 was authorized, page 12 345"
    assert comma_text(s, thousands_spaces(s)) == "on page 337 is the uh summary 28,000 was authorized, page 12 345"
    for ident in ("House Bill 10 001, the companion", "section 10 616, correcting", "Senate Bill 2020 643.",
                  "right below that's 45 331. And", "balances of 158,000 665,000 for"):
        assert thousands_spaces(ident) == [], ident
    words = [_w("of", 0, 1), _w("551", 1, 2, 0.96), _w("000", 1, 2, 0.91), _w("going", 2, 3)]
    outcome, change = plan_thousands(_seg("of 551 000 going", words))
    assert outcome == "repair" and change["new_text"] == "of 551,000 going"
    assert [w["text"] for w in change["new_words"]] == ["of", "551,000", "going"]
    assert change["new_words"][1]["confidence"] == 0.91
    assert plan_thousands(_seg("of 551 000", None, corrections={"raw_text": "x"}))[0] == "skip_text_corrections"
    assert plan_thousands(_seg("that's 45 331.", None)) == ("left_ambiguous", None)


def test_transcriber_commas_a_spaced_thousands_group():
    t = _transcribe_turns()
    ws = [(0.0, 0.4, " balance", 0.9), (0.4, 0.5, " of", 0.9), (0.5, 0.9, " 551", 0.96), (0.9, 1.2, " 000", 0.91),
          (1.2, 1.5, " going", 0.9)]
    assert t.group_thousands(ws) == [(0.0, 0.4, " balance", 0.9), (0.4, 0.5, " of", 0.9),
                                     (0.5, 1.2, " 551,000", 0.91), (1.2, 1.5, " going", 0.9)]
    ids = [(0.0, 0.4, " House", 0.9), (0.4, 0.5, " Bill", 0.9), (0.5, 0.9, " 10", 0.9), (0.9, 1.2, " 001", 0.9)]
    assert t.group_thousands(ids) == ids
