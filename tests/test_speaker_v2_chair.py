"""Speaker-ID v2 chair step: synthetic voices, no audio, no DB."""
from __future__ import annotations

import numpy as np

from legtrack_media.speakers.v2.chair import ChairParams, chair_step
from legtrack_media.speakers.v2.fusion import name_hearing, unit

RNG = np.random.default_rng(11)
DIM = 192


def voice() -> np.ndarray:
    return unit(RNG.standard_normal(DIM))


def say(base: np.ndarray, noise: float = 0.3) -> np.ndarray:
    return unit(base + noise * unit(RNG.standard_normal(DIM)))


CH, B = voice(), voice()
NAMES = ["Jane Tucker", "Bob Gilmore", "Ann Clark", "Tim Reed", "Sue Moss", "Lee Hart"]
ROSTER = [{"id": f"{n:08d}-0000-0000-0000-000000000000", "full_name": nm, "chamber": "senate",
           "committee": True, "role": "member"} for n, nm in enumerate(NAMES, 1)]
TUCKER, GILMORE = "leg:" + ROSTER[0]["id"], "leg:" + ROSTER[1]["id"]
PROC = ["Without objection, so ordered.", "Senator Reed, you're recognized.", "Seeing none, we move on.",
        "All those in favor say aye.", "Motion passes.", "Any other questions from the committee?"]


def roster(**roles):
    out = [dict(r) for r in ROSTER]
    for r in out:
        r["role"] = roles.get(r["full_name"].split()[-1].lower(), "member")
    return out


def hearing(cue_voices, extra_text=()):
    """Procedural turns 0.. in the given voices, then a few plain turns."""
    tv, cue_texts = {}, {}
    for i, v in enumerate(cue_voices):
        tv[i], cue_texts[i] = say(v), PROC[i % len(PROC)]
    for k in range(3):
        i = len(cue_voices) + k
        tv[i], cue_texts[i] = say(B), "I have a question about the fiscal note."
    texts = [cue_texts[i] for i in sorted(cue_texts)] + list(extra_text)
    return tv, texts, cue_texts


LIB = {TUCKER: unit(CH + 0.2 * voice()), GILMORE: unit(B + 0.2 * voice())}
MENTIONS_TUCKER = ["Thank you, Chairman Tucker.", "Chairman Tucker, a question."]


def test_two_agreeing_sources_name_the_presiding_turns():
    tv, texts, cue = hearing([CH] * 5, MENTIONS_TUCKER)
    out, dbg = chair_step(tv, texts, cue, {}, LIB, roster())
    assert set(out) == set(range(5)) and set(out.values()) == {TUCKER}
    assert dbg["votes"] == {"voice": TUCKER, "mention": TUCKER}


def test_disagreeing_sources_refuse():
    tv, texts, cue = hearing([CH] * 5, ["Thank you, Chairman Gilmore.", "Chairman Gilmore, a question."])
    out, dbg = chair_step(tv, texts, cue, {}, LIB, roster())
    assert out == {} and dbg["refused"] == "conflict"


def test_split_procedural_voice_refuses():
    # Half the procedural turns are other people: no single presiding voice.
    tv, texts, cue = hearing([CH] * 5 + [voice() for _ in range(5)], MENTIONS_TUCKER)
    out, dbg = chair_step(tv, texts, cue, {}, LIB, roster())
    assert out == {} and dbg["refused"] == "split"


def test_role_counts_only_when_enabled():
    tv, texts, cue = hearing([CH] * 5)
    ros = roster(tucker="chair")
    out, dbg = chair_step(tv, texts, cue, {}, LIB, ros)  # role off: voice alone is one source
    assert out == {} and dbg["refused"] == "one_source"
    out, dbg = chair_step(tv, texts, cue, {}, LIB, ros, ChairParams(role=True))
    assert set(out.values()) == {TUCKER} and dbg["votes"] == {"voice": TUCKER, "role": TUCKER}


def test_role_alone_never_names_and_a_co_chair_only_confirms():
    tv, texts, cue = hearing([CH] * 5)
    on = ChairParams(role=True)
    out, dbg = chair_step(tv, texts, cue, {}, {}, roster(tucker="chair"), on)
    assert out == {} and dbg["refused"] == "one_source"  # sole chair role, nothing else
    out, _ = chair_step(tv, texts, cue, {}, {}, roster(tucker="co_chair"), on)
    assert out == {}  # a lone co-chair row is not a source by itself
    out, dbg = chair_step(tv, texts, cue, {}, LIB, roster(tucker="co_chair", gilmore="co_chair"), on)
    assert set(out.values()) == {TUCKER} and dbg["votes"]["role"] == TUCKER  # confirms the voice


def test_stub_roster_gives_no_roster_sources():
    tv, texts, cue = hearing([CH] * 5, MENTIONS_TUCKER)
    small = roster(tucker="chair")[:4]
    out, dbg = chair_step(tv, texts, cue, {}, {}, small, ChairParams(role=True))
    assert "role" not in dbg.get("votes", {})
    assert dbg["votes"].get("mention") == TUCKER  # still resolves as a unique jurisdiction surname
    assert out == {}  # mention alone is one source


def test_fusion_only_names_turns_still_unnamed_as_chair():
    tv, texts, cue = hearing([CH] * 5, MENTIONS_TUCKER)
    sig = {0: {"text": GILMORE, "intro": GILMORE}}  # an intro on turn 0 is final

    def chair(tv_, named_, ent_):
        return chair_step(tv_, texts, cue, named_, ent_, roster())[0]

    res = name_hearing(tv, sig, LIB, turn_ms=dict.fromkeys(tv, 5000), chair=chair)
    assert res.named[0] == GILMORE and res.how[0] == "anchor"
    assert all(res.named[i] == TUCKER and res.how[i] == "chair" for i in range(1, 5))
    assert "chair" not in name_hearing(tv, sig, LIB, turn_ms=dict.fromkeys(tv, 5000)).how.values()


def test_inbound_titles_and_scoped_cochair_margin():
    cue = {0: "Call this meeting to order.", 1: "Mr. Chair,", 2: "Go ahead.",
           3: "Madam Chair.", 4: "Thank you.", 5: "Motion has been made."}
    tv = {i: np.array([1., 0.]) for i in (0, 2, 4, 5)}
    ros = roster(tucker="co_chair", gilmore="co_chair")
    def score(x):
        return np.array([x, np.sqrt(1 - x*x)])
    lib = {TUCKER: score(.68), GILMORE: score(.45), "other": score(.67)}
    def identify():
        return chair_step(tv, list(cue.values()), cue, {}, lib, ros, ChairParams(role=True))[0]
    assert identify() == dict.fromkeys(tv, TUCKER)
    lib["other"] = score(.7)
    assert not identify()
    lib["other"] = score(.32)
    lib[GILMORE] = score(.58)
    assert not identify()
