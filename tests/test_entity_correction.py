"""Unit tests for the entity-correction pass (W3) — the trust-critical logic.

Covers the panel's named cases: a garbled legislator name resolves + auto-applies
only when unique+high; an ambiguous/low match goes to review, never auto-applied;
an exact lexicon correction applies; a non-DB token is never invented.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from legtrack_media import entity_correction as ec
from legtrack_media.entity_correction import (
    classify,
    extract_candidates,
    resolve_against_sources,
    roster_sound_candidates,
    similarity,
)

# A tiny roster (platform-shaped rows): full_name + id.
ROSTER = [
    {"id": "leg-1", "full_name": "John Dismang"},
    {"id": "leg-2", "full_name": "Maria Gonzales Worthen"},
    {"id": "leg-3", "full_name": "Aaron Pilkington"},
]
LEX = {
    "agencies": [{"name": "Department of Human Services", "acronym": "DHS"}],
    "acronyms": [{"abbr": "DCFS", "expansion": "Division of Children and Family Services"}],
    "officerTitles": ["Speaker of the House"],
    "properNouns": ["Joint Budget Committee"],
}


def _resolve(token, witnesses=None):
    return resolve_against_sources(
        token, legislators=ROSTER, witnesses=witnesses or [], lexicon=LEX
    )


def test_similarity_basic() -> None:
    assert similarity("Dismang", "Dismang") == 1.0
    assert similarity("Dismank", "Dismang") > 0.8   # one-char garble
    assert similarity("zzzz", "Dismang") < 0.4


def test_garbled_legislator_autoapplies_tier_a() -> None:
    # "Dismank"/"Disman" -> "Dismang": unique high score -> Tier A.
    for token in ("Dismank", "Disman"):
        res = _resolve(token)
        assert res is not None and res.source == "legislator"
        assert res.replacement == "Dismang"
        assert classify(res) == "A"


def test_last_name_token_extraction_resolves_worthen() -> None:
    # A close garble resolves to the LAST-NAME token of "Maria Gonzales Worthen".
    res = _resolve("Worthan")
    assert res is not None and res.source == "legislator"
    assert res.replacement == "Worthen"


def test_low_confidence_single_token_is_suppressed_as_noise() -> None:
    # A weak single-token match ("Woren" ~0.71 to "Worthen") is below the single-
    # token floor — suppressed entirely so it never floods the review queue.
    assert _resolve("Woren") is None


def test_exact_lexicon_correction_applies() -> None:
    res = _resolve("CECs")
    assert res is not None and res.source == "lexicon"
    assert res.replacement == "CACs"
    assert classify(res) == "A"


def test_unresolved_token_is_never_autoapplied() -> None:
    # A token with no credible DB candidate must never reach Tier A.
    for token in ("Feit", "Fight", "Zelphandiar"):
        res = _resolve(token)
        assert res is None or classify(res) != "A"


def test_witness_org_is_a_correction_source() -> None:
    # An ASR'd org garble resolves against the hearing's captured witnesses.
    witnesses = [{"name": "Elizabeth Pulley", "org": "Children's Advocacy Centers of Arkansas", "title": None}]
    res = _resolve("Childrens Advocacy Centers of Arkansas", witnesses=witnesses)
    assert res is not None and res.source == "witness"


def test_ambiguous_match_is_queued_not_applied() -> None:
    # Two roster entries equally close -> not unique -> never Tier A.
    roster = [
        {"id": "a", "full_name": "Jon Smith"},
        {"id": "b", "full_name": "Jan Smith"},
    ]
    res = resolve_against_sources("Jen Smith", legislators=roster, witnesses=[], lexicon={})
    assert res is None or classify(res) != "A"


def test_possessive_is_never_stripped() -> None:
    # Surfaced by the backlog dry-run: "Matt Brown's"/"Lieutenant Governor's" must
    # NOT be "corrected" to the non-possessive form — that corrupts the transcript.
    roster = [{"id": "x", "full_name": "Matt Brown"}]
    assert resolve_against_sources("Matt Brown's", legislators=roster, witnesses=[], lexicon={}) is None
    lex = {"officerTitles": ["Lieutenant Governor"]}
    assert resolve_against_sources("Lieutenant Governor's", legislators=[], witnesses=[], lexicon=lex) is None


def test_fuzzy_lexicon_match_is_capped_at_review() -> None:
    # "State Treasurer" -> "State Treasury" is a meaning change; a fuzzy lexicon
    # match must never auto-apply (Tier B at most).
    lex = {"properNouns": ["State Treasury"]}
    res = resolve_against_sources("State Treasurer", legislators=[], witnesses=[], lexicon=lex)
    assert res is not None and res.source == "lexicon"
    assert classify(res) != "A"


def test_extract_candidates_finds_proper_nouns_and_acronyms() -> None:
    spans = extract_candidates("the witness Tiffany Wright from DCFS testified")
    toks = [t for t, _, _ in spans]
    assert any("Tiffany Wright" in t for t in toks)
    assert "DCFS" in toks
    # short/lowercase tokens are not candidates
    assert "the" not in toks and "from" not in toks


# Chamber-tagged roster rows for the misheard-member-name candidates.
CHAMBERS = [
    {"id": "rice", "full_name": "Terry Rice", "chamber": "S", "jurisdiction": "AR"},
    {"id": "rapert", "full_name": "Jason Rapert", "chamber": "S", "jurisdiction": "AR"},
    {"id": "hickey", "full_name": "Jimmy Hickey Jr.", "chamber": "S", "jurisdiction": "AR"},
    {"id": "ross-h", "full_name": "Rodney Rose", "chamber": "H", "jurisdiction": "AR"},
    {"id": "lund", "full_name": "Jack Lundstrum", "chamber": "H", "jurisdiction": "AR"},
    {"id": "brooks", "full_name": "Keith Brooks", "chamber": "H", "jurisdiction": "AR"},
    {"id": "burkes", "full_name": "Rebecca Burkes", "chamber": "H", "jurisdiction": "AR"},
    {"id": "petty", "full_name": "Rebecca Petty", "chamber": "H", "jurisdiction": "AR"},
    {"id": "burkes-2", "full_name": "Rebecca Burkes", "chamber": "H", "jurisdiction": "AR"},
]


def test_misheard_member_name_offers_the_chamber_member_who_sounds_alike() -> None:
    # Prod 3875e86c: "Senator Ross" was Sen. Terry Rice. Same Soundex (R200),
    # same chamber; the House member Rose is never offered for a senator.
    cands = roster_sound_candidates("Senator Ross", CHAMBERS)
    assert [c["id"] for c in cands] == ["rice"]
    assert cands[0]["text"] == "Senator Rice" and cands[0]["source"] == "roster_sound"
    assert [c["id"] for c in roster_sound_candidates("Representative Lundstrom", CHAMBERS)] == ["lund"]
    assert [c["id"] for c in roster_sound_candidates("Okay Senator Hickee", CHAMBERS)] == ["hickey"]
    # Closest spelling leads among same-sounding surnames (Burkes over Brooks).
    # A person the roster lists twice is offered once.
    assert [c["id"] for c in roster_sound_candidates("Representative Burks", CHAMBERS)] == ["burkes", "brooks"]
    # A possessive stays a possessive.
    assert roster_sound_candidates("Senator Ross's", CHAMBERS)[0]["text"] == "Senator Rice's"


def test_a_real_member_or_a_non_title_span_gets_no_roster_candidates() -> None:
    assert roster_sound_candidates("Senator Rice", CHAMBERS) == []
    assert roster_sound_candidates("Representative Keith Brooks", CHAMBERS) == []
    assert roster_sound_candidates("Senator Hickey", CHAMBERS) == []  # suffix skipped
    assert roster_sound_candidates("Senator Rice's", CHAMBERS) == []  # possessive of a member
    assert roster_sound_candidates("Representative Petty All", CHAMBERS) == []  # span ran on
    assert roster_sound_candidates("Ross", CHAMBERS) == []             # no title
    assert roster_sound_candidates("Senator Zelphandiar", CHAMBERS) == []  # nobody close


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self):
        return self.rows

    def all(self):
        return self.rows


class _Db:
    """Fake session: witnesses, segments, decided rows, then the pending-row delete."""

    def __init__(self, segments, decided=()):
        self.results = [_Rows([]), _Rows(segments), _Rows(list(decided)), _Rows([])]
        self.added = []

    async def execute(self, _stmt):
        return self.results.pop(0)

    def add(self, row):
        self.added.append(row)


def test_misheard_member_name_is_queued_for_review_and_the_text_is_left_alone(monkeypatch) -> None:
    async def legislators():
        return CHAMBERS

    monkeypatch.setattr("legtrack_media.platform.get_legislators", legislators)
    monkeypatch.setattr(ec, "load_lexicon", lambda: {"properNouns": ["Senate Rules"]})
    seg = SimpleNamespace(idx=3, text="Thank you. Senator Ross, you're recognized.", text_corrections=None)
    db = _Db([seg])
    stats = asyncio.run(ec.apply_corrections(SimpleNamespace(id="h", jurisdiction="AR"), db))

    assert seg.text == "Thank you. Senator Ross, you're recognized." and seg.text_corrections is None
    assert stats["auto_applied"] == 0 and stats["queued"] == 1 and stats["roster_sound"] == 1
    (row,) = db.added
    assert row.raw_token == "Senator Ross" and row.status == "pending"
    assert [c["text"] for c in row.candidates] == ["Senator Rice", "Senate Rules"]


def test_a_decided_token_is_not_queued_again_and_human_fixes_survive_a_rerun(monkeypatch) -> None:
    async def legislators():
        return CHAMBERS

    monkeypatch.setattr("legtrack_media.platform.get_legislators", legislators)
    monkeypatch.setattr(ec, "load_lexicon", lambda: {"properNouns": ["Senate Rules"]})
    raw = "Thank you. Senator Ross, you're recognized."
    fixed = {"token": "Senator Ross", "replacement": "Senator Rice", "source": "swipe", "human": True}
    seg = SimpleNamespace(idx=3, text="Thank you. Senator Rice, you're recognized.",
                          text_corrections={"raw_text": raw, "corrections": [fixed]})
    other = SimpleNamespace(idx=4, text=raw, text_corrections=None)
    db = _Db([seg, other], decided=[(4, "Senator Ross")])
    stats = asyncio.run(ec.apply_corrections(SimpleNamespace(id="h", jurisdiction="AR"), db))

    assert seg.text == "Thank you. Senator Rice, you're recognized."
    assert seg.text_corrections["raw_text"] == raw and seg.text_corrections["corrections"] == [fixed]
    assert other.text == raw and db.added == [] and stats["queued"] == 0


# --- keep-as-heard rules (swipe review) ---------------------------------------

PERSON = {"source": "legislator", "score": 0.8}


def _keep(token, cand, *, roster=(), witnesses=(), context=None):
    return ec.keep_as_heard_rule(token, context if context is not None else f"so {token} today",
                                 [cand], roster=list(roster), witness_names=list(witnesses))


def test_an_ordinary_word_is_kept_unless_it_could_be_a_name_in_this_hearing() -> None:
    assert _keep("Ready", {**PERSON, "text": "Read"}) == ec.KEEP_AS_HEARD
    assert _keep("Pretty", {**PERSON, "text": "Petty"}) == ec.KEEP_AS_HEARD
    # "Ready" could be a misspelling of a listed witness (same first letter and Soundex)
    assert _keep("Ready", {**PERSON, "text": "Read"}, witnesses=["Sam Reddy"]) is None


def test_terms_office_same_words_and_other_person_rules() -> None:
    assert _keep("Arkansas Towing", {"source": "lexicon", "text": "Arkansas Code"}) == ec.KEEP_TERMS
    assert _keep("Madam Clerk", {**PERSON, "text": "Clark"}) == ec.KEEP_OFFICE
    assert _keep("Clint Ballard", {"source": "witness", "text": "Clint and Joy Ballard"},
                 witnesses=["Clint and Joy Ballard"]) == ec.KEEP_SAME_WORDS
    assert _keep("Matt Gilmore", {**PERSON, "text": "Ben Gilmore"},
                 roster=[{"full_name": "Ben Gilmore", "chamber": "S"}]) == ec.KEEP_OTHER_PERSON


def test_titled_names_and_misheard_members_stay_for_a_reviewer() -> None:
    roster = [{"full_name": "John Dismang", "chamber": "S"}]
    assert _keep("Senator Dismant", {**PERSON, "text": "Dismang"}, roster=roster) is None
    assert _keep("Senator Dismang", {**PERSON, "text": "John Dismang"}, roster=roster) == ec.EXACT_ROSTER_RULE
    assert _keep("Senator Ross", {"source": "roster_sound", "text": "Senator Rice"}, roster=roster) is None
    # a title right before the token: somebody's name, maybe misheard
    assert _keep("Irby", {**PERSON, "text": "Kirby"}, context="thank you Ms. Irby for") is None


def test_witness_strings_lose_agenda_debris() -> None:
    assert ec.clean_witness_text("a. Fort Chaffee        118") == "Fort Chaffee"
    assert ec.clean_witness_text("Jane Doe)") == "Jane Doe"
    assert ec.clean_witness_text("Jane Doe") == "Jane Doe"


def test_a_name_said_right_is_not_queued_and_other_states_are_never_candidates(monkeypatch) -> None:
    async def legislators():
        return [*CHAMBERS, {"id": "ms-1", "full_name": "Terry Ricer", "chamber": "S", "jurisdiction": "MS"}]

    monkeypatch.setattr("legtrack_media.platform.get_legislators", legislators)
    monkeypatch.setattr(ec, "load_lexicon", lambda: {"properNouns": []})
    seg = SimpleNamespace(idx=1, text="Thank you, Senator Rice, for the bill.", text_corrections=None)
    db = _Db([seg])
    asyncio.run(ec.apply_corrections(SimpleNamespace(id="h", jurisdiction="AR"), db))
    assert seg.text == "Thank you, Senator Rice, for the bill."
    assert not any("Ricer" in c["text"] for r in db.added for c in r.candidates)
    assert all(r.raw_token != "Senator Rice" for r in db.added)
