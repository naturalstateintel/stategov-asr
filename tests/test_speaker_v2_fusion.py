"""Speaker-ID v2 fusion: synthetic voices, no audio, no DB."""
from __future__ import annotations

import numpy as np

from legtrack_media.speakers.v2.fusion import (
    FusionParams,
    FusionResult,
    anchor_groups,
    anchor_name,
    mixed_guard,
    name_hearing,
    nonspeech,
    trimmed,
    unit,
)
from legtrack_media.speakers.v2.library import entries_from
from legtrack_media.speakers.v2.tiers import tier

RNG = np.random.default_rng(7)
DIM = 192


def voice() -> np.ndarray:
    return unit(RNG.standard_normal(DIM))


def say(base: np.ndarray, noise: float = 0.3) -> np.ndarray:
    """A turn by `base`: cosine to the voice ~0.95, to another sample ~0.9."""
    return unit(base + noise * unit(RNG.standard_normal(DIM)))


def row(text: str = "", intro: str = "") -> dict:
    return {"text": text, "intro": intro}


A, B, C = voice(), voice(), voice()
GAL = FusionParams(prop="gallery")  # per-turn propagation; default is "cluster"


def test_anchor_rule_strong_needs_intro_or_two_families():
    assert anchor_name(row(intro="leg:a", text="leg:a")) == ("leg:a", "intro")
    assert anchor_name(row(text="leg:a")) == (None, None)  # text alone is weak
    assert anchor_name({"text": "x", "video": "x"}) == ("x", "strong")
    assert anchor_name({"text": "x", "video": "y"}) == (None, None)  # families disagree


def test_anchors_propagate_by_voice_in_hearing():
    tv = {0: say(A), 1: say(A), 2: say(B), 3: say(B), 4: say(A), 5: say(B), 6: say(C)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b", "b"), 3: row("b", "b")}
    res = name_hearing(tv, sig, {}, GAL)
    assert res.named[4] == "a" and res.how[4] == "voice-in"
    assert res.named[5] == "b" and res.how[5] == "voice-in"
    assert 6 not in res.named  # a stranger: no evidence, no name
    assert {res.how[i] for i in (0, 1, 2, 3)} == {"anchor"}
    res = name_hearing(tv, sig, {})  # default: cluster propagation
    assert (res.named[4], res.how[4]) == ("a", "cluster")
    assert (res.named[5], res.how[5]) == ("b", "cluster")
    assert 6 not in res.named


def test_library_reference_names_a_turn_with_no_anchor_in_hearing():
    tv = {0: say(A), 1: say(A), 2: say(C)}
    sig = {0: row("a", "a"), 1: row("a", "a")}
    lib = {"c": unit(C + 0.1 * voice())}
    res = name_hearing(tv, sig, lib, GAL)
    assert res.named[2] == "c" and res.how[2] == "voice-lib"
    res = name_hearing(tv, sig, lib)
    assert res.named[2] == "c" and res.how[2] == "ccen-lib"  # unanchored cluster, library centroid


def test_voice_contradiction_blocks_a_weak_cue():
    # A is anchored; a recognition says the next turn is B but the voice is A's.
    tv = {0: say(A), 1: say(A), 2: say(A), 3: say(B), 4: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b"), 3: row("b", "b"), 4: row("b", "b")}
    res = name_hearing(tv, sig, {})
    assert res.how.get(2) != "weak-text"
    assert res.named.get(2) == "a"  # voice, not the contradicted cue


def test_uncontradicted_weak_cue_is_accepted():
    tv = {0: say(A), 1: say(A), 2: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b")}
    res = name_hearing(tv, sig, {})
    assert res.named[2] == "b" and res.how[2] == "weak-text"


def test_regex_only_cue_needs_voice_support():
    # An address cue ("Mr. White") names the next turn, but the reader read past it
    # and the voice is someone else's (Spivey): no name. With the voice, accepted.
    tv = {0: say(A), 1: say(A), 2: say(C), 3: say(B), 4: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: {**row("b"), "regex_only": True},
           3: row("b", "b"), 4: row("b", "b")}
    res = name_hearing(tv, sig, {}, GAL)
    assert res.how.get(2) != "weak-text" and res.named.get(2) != "b"
    assert name_hearing(tv, sig, {}, FusionParams(prop="gallery", regex_voice=False)).named[2] == "b"
    tv[2] = say(B)
    res = name_hearing(tv, sig, {}, GAL)
    assert res.named[2] == "b" and res.how[2] == "weak-text" and res.score[2] >= 0.55


def test_consistency_drop_removes_a_cue_whose_voice_is_someone_else():
    # No anchors at all, so pass 1 cannot contradict anything. Turn 3 is cued as
    # "a" but sounds like "b"; consistency drops it and voice re-names it.
    tv = {0: say(A), 1: say(A), 2: say(A), 3: say(B), 4: say(B), 5: say(B)}
    sig = {0: row("a"), 1: row("a"), 2: row("a"), 3: row("a"), 4: row("b"), 5: row("b")}
    res = name_hearing(tv, sig, {}, GAL)
    assert res.named[3] == "b" and res.how[3] == "voice-in"
    assert all(res.how[i] == "weak-text" for i in (0, 1, 2, 4, 5))
    assert name_hearing(tv, sig, {}).named[3] == "b"
    # Without the consistency pass the wrong cue would stand.
    assert name_hearing(tv, sig, {}, FusionParams(prop="gallery", iters=0)).named[3] == "a"


def test_intro_anchor_survives_consistency():
    tv = {0: say(B), 1: say(A), 2: say(A), 3: say(B), 4: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("a", "a"), 3: row("b"), 4: row("b")}
    res = name_hearing(tv, sig, {})
    assert res.named[0] == "a" and res.how[0] == "anchor"  # self-intro is final


def test_margin_refuses_between_two_close_references():
    base = voice()
    probe = say(base, 0.2)
    x = unit(base + 0.25 * voice())
    y = unit(base + 0.25 * voice())
    tv = {0: probe}
    res = name_hearing(tv, {}, {"x": x, "y": y}, GAL)
    assert 0 not in res.named
    # Same probe, runner-up far away: named.
    res = name_hearing(tv, {}, {"x": x, "z": unit(C)}, GAL)
    assert res.named[0] == "x" and res.how[0] == "voice-lib"
    tv = {0: probe, 1: say(base, 0.2)}  # same refusal for an unanchored cluster
    assert name_hearing(tv, {}, {"x": x, "y": y}).named == {}


def test_cluster_needs_80_percent_of_its_named_turns_to_agree():
    # One voice cluster (A's voice) whose lone text cues split 2:2 between two names.
    tv = {i: say(A) for i in range(5)}
    tv.update({5: say(B), 6: say(B)})
    sig = {0: row("a"), 1: row("a"), 2: row("b"), 3: row("b"), 5: row("b", "b"), 6: row("b", "b")}
    p = FusionParams(iters=0)  # keep the split; consistency would otherwise prune it
    assert 4 not in name_hearing(tv, sig, {}, p).named
    sig[2] = sig[3] = row("a")  # now 4:0 for "a"
    res = name_hearing(tv, sig, {}, p)
    assert (res.named[4], res.how[4]) == ("a", "cluster")


def test_cluster_turn_must_still_clear_t_low():
    tv = {0: say(A), 1: say(A), 2: say(A), 3: say(B), 4: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 3: row("b", "b"), 4: row("b", "b")}
    assert name_hearing(tv, sig, {}).named[2] == "a"
    assert 2 not in name_hearing(tv, sig, {}, FusionParams(t_low=0.999, t_turn=9)).named


def test_turn_pass_names_a_free_turn_whose_cluster_refused():
    # Two similar voices (cosine 0.6) fall into one cluster whose intros split
    # 2:2, so cluster propagation refuses; free turn 4 (voice A) is still far
    # closer to "a" than to "b" and gets named on its own.
    vb = unit(A + 1.33 * C)
    tv = {i: say(A, 0.05) for i in (0, 1, 4)}
    tv.update({2: say(vb, 0.05), 3: say(vb, 0.05)})
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b", "b"), 3: row("b", "b")}
    p = FusionParams(iters=0)
    assert 4 not in name_hearing(tv, sig, {}, FusionParams(iters=0, t_turn=9)).named
    res = name_hearing(tv, sig, {}, p)
    assert res.named[4] == "a" and res.how[4] == "turn-in"
    # A stricter margin than the gap between the two voices refuses.
    assert 4 not in name_hearing(tv, sig, {}, FusionParams(iters=0, m_turn=0.6)).named


def test_multi_row_library_entry_scores_its_best_row():
    # "c" has two library hearings that sound different; the probe matches one.
    c1, c2 = unit(C + 1.2 * voice()), unit(C + 1.2 * voice())
    rows = np.stack([c1, c2])
    tv = {0: say(A), 1: say(A), 2: say(c1, 0.1)}
    sig = {0: row("a", "a"), 1: row("a", "a")}
    p = FusionParams(prop="gallery", t_lib=0.9)
    assert 2 not in name_hearing(tv, sig, {"c": unit(rows.mean(0))}, p).named
    assert name_hearing(tv, sig, {"c": rows}, p).named[2] == "c"
    assert entries_from({"c": {"h1": c1, "h2": c2}}, multi=True)["c"].shape == (3, DIM)  # rows + mean


def test_single_reference_never_names_without_a_runner_up():
    res = name_hearing({0: say(A)}, {}, {"a": A})
    assert res.named == {}


def test_turns_under_1_5_s_are_never_named():
    tv = {0: say(A), 1: say(A), 2: say(B), 3: say(B), 4: say(A), 5: say(A)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b", "b"), 3: row("b", "b"), 5: row("a", "a")}
    ms = {0: 5000, 1: 5000, 2: 5000, 3: 5000, 4: 1499, 5: 1000}
    res = name_hearing(tv, sig, {}, turn_ms=ms)
    assert 4 not in res.named and 5 not in res.named
    assert res.named[0] == "a"


def test_anchor_groups_need_two_turns():
    tv = {0: say(A), 1: say(A), 2: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b", "b")}
    g = anchor_groups(tv, sig)
    assert set(g) == {"a"} and g["a"][1] == 2
    assert float(g["a"][0] @ A) > 0.9


def test_library_seeding_weak_rule_takes_lone_text_cues():
    tv = {0: say(A), 1: say(A), 2: say(B), 3: say(B)}
    sig = {0: row("a"), 1: row("a"), 2: {"face": "b"}, 3: {"face": "b"}}
    assert set(anchor_groups(tv, sig)) == {"a"}  # weak default: text alone counts, face alone never
    assert anchor_groups(tv, sig, rules="strong") == {}


def test_trimmed_drops_an_outlier():
    vs = [say(A), say(A), say(A), say(B)]
    c, n = trimmed(vs, 0.5)
    assert n == 3 and float(c @ A) > 0.95


def test_library_entries_exclude_hearing_and_drop_cross_hearing_outlier():
    per = {"a": {"h1": say(A), "h2": say(A), "h3": say(A), "h4": say(B)}, "b": {"h1": say(B)}}
    ent = entries_from(per)
    assert float(ent["a"] @ A) > 0.95  # h4 (someone else's voice) dropped
    ent = entries_from(per, exclude="h1")
    assert "b" not in ent  # a hearing never vouches for itself


def test_library_excludes_twin_hearings():
    # h1 and h1b are two ingests of one video: naming h1 must not lean on h1b.
    per = {"b": {"h1": say(B), "h1b": say(B)}, "c": {"h1b": say(C), "h2": say(C)}}
    assert "b" in entries_from(per, exclude="h1")  # the twin would vouch for it
    ent = entries_from(per, exclude={"h1", "h1b"})
    assert "b" not in ent and "c" in ent


def test_single_turn_rows_need_agreement():
    # Rows built from one anchor turn: a lone one never counts, two must agree, and
    # one that disagrees with the person's other rows is dropped.
    one = {("a", "h1"), ("a", "h2"), ("b", "h1"), ("c", "h1"), ("c", "h2"), ("d", "h3")}
    per = {"a": {"h1": say(A, 0.1), "h2": say(A, 0.1)},          # two agreeing singles
           "b": {"h1": say(B)},                                  # a lone single
           "c": {"h1": say(C, 0.1), "h2": say(A, 0.1)},          # two singles that disagree
           "d": {"h1": say(B, 0.1), "h2": say(B, 0.1), "h3": say(C, 0.1)}}  # a stray single
    ent = entries_from(per, single=one)
    assert "a" in ent and "b" not in ent and "c" not in ent
    assert float(ent["d"] @ B) > 0.95  # the h3 single (someone else) is dropped
    assert "a" not in entries_from(per, exclude="h1", single=one)  # one single left
    assert "b" in entries_from(per)  # without the flag a row counts as before


def test_nonspeech_is_long_and_nearly_wordless():
    assert nonspeech(90_000, "You. You. " * 5)            # 10 words in 1.5 min
    assert not nonspeech(90_000, "word " * 200)           # 133 wpm: real speech
    assert not nonspeech(30_000, "You.")                  # short turns are left alone
    assert nonspeech(60_000, "") and not nonspeech(59_999, "")


def _guard_case():
    """A and B anchored twice each; turns 4 (named a) and 5 (named b)."""
    tv = {0: say(A), 1: say(A), 2: say(B), 3: say(B), 4: say(A), 5: say(B)}
    sig = {0: row("a", "a"), 1: row("a", "a"), 2: row("b", "b"), 3: row("b", "b")}
    res = FusionResult(named={0: "a", 1: "a", 2: "b", 3: "b", 4: "a", 5: "b"},
                       how={0: "anchor", 1: "anchor", 2: "anchor", 3: "anchor", 4: "weak-text", 5: "voice-in"},
                       score={0: None, 1: None, 2: None, 3: None, 4: None, 5: 0.9})
    return tv, sig, res


def test_mixed_guard_unnames_a_two_voice_turn_and_keeps_a_one_voice_turn():
    tv, sig, res = _guard_case()
    wins = {4: np.stack([say(A), say(B), say(B)]),   # chair's line + the member's answer
            5: np.stack([say(B), say(B), say(B)])}
    dropped = mixed_guard(tv, wins, res, sig, {})
    assert [(d[0], d[1], d[2]) for d in dropped] == [(4, "a", "b")]
    assert 4 not in res.named and 4 not in res.how and 4 not in res.score
    assert res.named[5] == "b"


def test_mixed_guard_exempts_intro_anchors_and_single_window_turns():
    tv, sig, res = _guard_case()
    wins = {0: np.stack([say(B), say(B)]),   # intro anchor: final even if it sounds mixed
            4: np.stack([say(B)])}           # one window: nothing to compare
    assert mixed_guard(tv, wins, res, sig, {}) == []
    assert res.named[0] == "a" and res.named[4] == "a"
    sig[2] = row("b")  # a weak (non-intro) row is not exempt
    res.how[2] = "weak-text"
    wins = {2: np.stack([say(A), say(A)])}
    assert [d[0] for d in mixed_guard(tv, wins, res, sig, {})] == [2]


def test_tier_needs_text_evidence_or_a_strong_voice_score():
    assert tier("anchor", None) == tier("chair", 0.5) == tier("turn-lib", 0.76) == "auto"
    assert tier("ccen-lib", 0.75) == tier("weak-text", 0.8) == tier("cluster", 0.6) == "auto"
    assert tier("ccen-lib", 0.74) == tier("weak-text", 0.5) == tier("cluster", 0.59) == "suggest"
    assert tier("weak-text", None) == tier("cluster", None) == "suggest"


def test_tier_never_auto_publishes_an_unvetted_external_name():
    # ASR alone spelled it: on the witness list / known / in the library or not at all.
    assert tier("anchor", None, vetted=False) == tier("ccen-lib", 0.95, vetted=False) == "suggest"
    assert tier("anchor", None, vetted=True) == "auto"


def test_a_turn_that_addresses_the_named_legislator_is_never_auto():
    from legtrack_media.speakers.v2.tiers import addresses

    merged = "Thank you, Senator. Representative ferguson. Thank you, Mr. Chairman, a quick question."
    assert addresses(merged, "Kenneth B. Ferguson") and addresses("Thank you, Senator Hickey.", "Jimmy Hickey, Jr")
    assert not addresses("Representative Ferguson for the record.", "Kenneth B. Ferguson")  # opens the turn
    assert not addresses(merged, "Jim Wooten") and not addresses(None, "Jim Wooten")
    assert tier("ccen-lib", 0.9, addressed=True) == "suggest"


def test_witness_rows_yield_person_names():
    from legtrack_media.speakers.v2.tiers import witness_people

    rows = ["1. Huntsville School District - Mr. Bailey Cotton, Director of Facilities, Safety, and Technology",
            "Arkansas Department of Energy and Environment (ADEE)", "Dr. Yukiko Taylor", "Ann Lee\nMr. Jim Hudson",
            "Department of Human Services \u2013 Division of County Operations with Sifter Solutions Inc."]
    assert witness_people(rows) == ["Bailey Cotton", "Yukiko Taylor", "Ann Lee", "Jim Hudson"]


def test_column_typed_rows_and_messy_names_are_vetted_by_the_person_inside():
    from legtrack_media.speakers.v2.reader import ext_identity
    from legtrack_media.speakers.v2.tiers import witness_names, witness_people

    assert witness_people(["Health Department          Cameron Witt \r\n1/26 STATE MEDICAL BOARD"]) == ["Cameron Witt"]
    names = witness_names(["Huntsville School District - Mr. Bailey Cotton", "Ann Lee"],
                          ["DFA - Revenue Services Division        Adam Penman \r\nMr. Jim Hudson", ""])
    assert names == ["Huntsville School District - Mr. Bailey Cotton", "Ann Lee", "Adam Penman", "Jim Hudson",
                     "Bailey Cotton"]
    assert ext_identity("Bailey Cotton").key in {ext_identity(n).key for n in names}


def _wrow(idx, name, method="anchor", score=None):
    from legtrack_media.speakers.v2.reader import ext_identity

    return {"segment_idx": idx, "identity_key": ext_identity(name).key, "display_name": name,
            "legislator_id": None, "method": method, "score": score}


def test_a_witness_who_introduces_themselves_is_vetted_by_the_witness_list():
    from legtrack_media.speakers.v2.tiers import assign_tiers

    rows = [_wrow(2, "Baily Coton"), _wrow(5, "Baily Coton", "cluster", 0.93)]
    text = {2: "Good morning. My name is Baily Coton, director of facilities.", 5: "Normally three bids."}
    wit = ["Huntsville School District - Mr. Bailey Cotton, Director of Facilities"]
    renamed = assign_tiers(rows, set(), text, wit)
    assert [r["tier"] for r in rows] == ["auto", "auto"]
    assert {r["display_name"] for r in rows} == {"Bailey Cotton"}  # the list's spelling wins
    assert list(renamed) == ["ext:baily coton"] and renamed["ext:baily coton"].key == "ext:bailey cotton"


def test_witness_intro_rule_refuses_without_a_list_match_an_intro_or_when_addressing_someone():
    from legtrack_media.speakers.v2.tiers import assign_tiers

    wit = ["Mr. Bailey Cotton"]
    cases = [
        ({2: "My name is Chris McCoy."}, "Chris McCoy", wit),  # not on the list
        ({2: "Good morning. My name is Bailey Cotton."}, "Bailey Cotton", ["Mr. Brian Cotton"]),  # first names differ
        ({2: "Our next witness is Bailey Cotton."}, "Bailey Cotton", ["Bailey Cotton\nSam Lee"]),  # not a self-intro
        ({2: "Thank you, Senator Rice. My name is Bailey Cotton."}, "Bailey Cotton", ["Huntsville - Bailey Cotton"]),
        ({2: "I'm Bailey Cotton."}, "Bailey Cotton", []),  # no witness list
    ]
    for text, name, w in cases:
        rows = [_wrow(2, name)]
        assert assign_tiers(rows, set(), text, w) == {} and rows[0]["tier"] == "suggest", text
    # a cluster turn never vouches on its own: the rule reads anchor turns only
    rows = [_wrow(2, "Bailey Cotton", "cluster", 0.9)]
    assert assign_tiers(rows, set(), {2: "My name is Bailey Cotton."}, ["Huntsville - Bailey Cotton"]) == {}
    # "Mr. Chair" is not someone else
    rows = [_wrow(2, "Bailey Cotton")]
    assigned = assign_tiers(rows, set(), {2: "Thank you, Mr. Chair. I'm Bailey Cotton."}, ["Huntsville - Bailey Cotton"])
    assert rows[0]["tier"] == "auto" and assigned
