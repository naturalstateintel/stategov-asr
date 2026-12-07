"""Swipe review: the pure parts (the DB round trips are in test_swipe_db.py)."""
from __future__ import annotations

from types import SimpleNamespace

from legtrack_media import swipe
from legtrack_media.speakers.v2.live import SWIPE_REJECT_KIND

ROSTER = [
    {"id": "s-hill", "full_name": "Ricky Hill", "chamber": "S"},
    {"id": "h-hill", "full_name": "Rick Hill", "chamber": "H"},
    {"id": "h-smith1", "full_name": "Carlton Smith", "chamber": "H"},
    {"id": "h-smith2", "full_name": "Jeff Smith Jr.", "chamber": "H"},
    {"id": "s-clark", "full_name": "Alan Clark", "chamber": "S"},
    {"id": "h-mcc", "full_name": "Robin Lundstrum McCollum", "chamber": "H"},
]


def test_exact_roster_member_needs_a_title_and_one_member_of_that_chamber():
    assert swipe.exact_roster_member("Senator Hill", ROSTER)["id"] == "s-hill"
    assert swipe.exact_roster_member("Representative Hill", ROSTER)["id"] == "h-hill"
    assert swipe.exact_roster_member("Sen. Clark's", ROSTER)["id"] == "s-clark"
    assert swipe.exact_roster_member("Senator Alan Clark", ROSTER)["id"] == "s-clark"
    assert swipe.exact_roster_member("Representative McCollum", ROSTER)["id"] == "h-mcc"


def test_exact_roster_member_refuses_anything_unsure():
    assert swipe.exact_roster_member("Representative Smith", ROSTER) is None  # two Smiths
    assert swipe.exact_roster_member("Senator Bob Clark", ROSTER) is None  # first name differs
    assert swipe.exact_roster_member("Senator Clarke", ROSTER) is None  # not exact
    assert swipe.exact_roster_member("Clark", ROSTER) is None  # no title
    assert swipe.exact_roster_member("Senator Hill Thank", ROSTER) is None  # span ran on
    assert swipe.exact_roster_member("Senator Rice", ROSTER) is None  # nobody


def test_only_the_owner_decides_rename_and_entity_cards():
    assert swipe.may_decide("auto_spot", "someone@else.com")
    assert swipe.may_decide("misheard", "someone@else.com")
    assert not swipe.may_decide("rename", "someone@else.com")
    assert not swipe.may_decide("entity", "someone@else.com")
    assert swipe.may_decide("rename", "Admin@Example.org")
    assert not swipe.may_decide("nope", "admin@example.org")


def test_spot_sample_is_stable_and_near_the_rate():
    keys = [swipe._sample_key("spot", "h", i) for i in range(4000)]
    assert keys == [swipe._sample_key("spot", "h", i) for i in range(4000)]
    share = sum(k < 0.2 for k in keys) / len(keys)
    assert 0.17 < share < 0.23


def test_intro_quote_and_witness_row():
    assert swipe._intro_quote("Thank you. My name is Jane Doe and I represent") == "My name is Jane Doe"
    assert swipe._intro_quote("no intro here") is None
    rows = [(1, "Bob Stone", "Bob Stone, AFL-CIO"), (2, "Jane Doe", "Jane Doe, ACLU")]
    assert swipe._witness_row("Jane Doe", rows) == 2
    assert swipe._witness_row("Jim Doe", rows) is None


def test_text_cards_split_misheard_from_spelling():
    assert swipe.text_deck([{"source": "roster_sound", "text": "Senator Rice"}]) == "misheard"
    assert swipe.text_deck([{"source": "lexicon", "text": "DFA"}]) == "entity"
    assert swipe.text_deck(None) == "entity"


def test_a_card_goes_stale_when_its_segments_move_on():
    card = SimpleNamespace(kind="speaker", deck="auto_spot", segment_idxs=[1, 2], identity_key="leg:a", meta=None)
    seg = lambda m, k: SimpleNamespace(source_method=m, evidence={"identity_key": k})  # noqa: E731
    assert swipe._card_is_live(card, {1: seg("speaker_v2", "leg:a"), 2: seg("speaker_v2", "leg:a")})
    assert not swipe._card_is_live(card, {1: seg("speaker_v2", "leg:a"), 2: seg("manual", "leg:a")})
    assert not swipe._card_is_live(card, {1: seg("speaker_v2", "leg:a"), 2: seg("speaker_v2", "leg:b")})
    assert not swipe._card_is_live(card, {1: seg("speaker_v2", "leg:a")})
    text = SimpleNamespace(kind="text", deck="entity", segment_idxs=[1], raw_token="Senator Ross", meta=None)
    assert swipe._card_is_live(text, {1: SimpleNamespace(text="Thanks Senator Ross.")})
    assert not swipe._card_is_live(text, {1: SimpleNamespace(text="Thanks Senator Rice.")})


def test_a_segment_print_ignores_spelling_fixes_but_not_a_new_line():
    seg = SimpleNamespace(idx=4, start_ms=40_000, text="Thank you, Senator Ross.", text_corrections=None)
    fixed = SimpleNamespace(idx=4, start_ms=40_000, text="Thank you, Senator Rice.",
                            text_corrections={"raw_text": "Thank you, Senator Ross."})
    prints = swipe.segment_prints([seg])
    assert swipe.prints_match(prints, {4: fixed})
    assert not swipe.prints_match(prints, {4: SimpleNamespace(start_ms=40_000, text="Adjourned.", text_corrections=None)})
    assert not swipe.prints_match(prints, {4: SimpleNamespace(start_ms=41_000, text=seg.text, text_corrections=None)})
    assert not swipe.prints_match(prints, {})
    assert swipe.prints_match(None, {})  # made before fingerprints: not checked


def test_reject_marker_matches_the_v2_writer():
    assert swipe.REJECT_KIND == SWIPE_REJECT_KIND


def test_media_uses_existing_bunny_urls_only():
    h = SimpleNamespace(audio_url="https://arkleg-state.b-cdn.net/a.mp3", video_url="https://arkleg-state.b-cdn.net/v.mp4")
    assert swipe._media(h) == {"audio_url": h.audio_url, "video_url": h.video_url}
    h = SimpleNamespace(audio_url=None, video_url="https://arkleg-state.b-cdn.net/v.mp4")
    assert swipe._media(h) == {"audio_url": h.video_url, "video_url": h.video_url}
    assert swipe._media(SimpleNamespace(audio_url=None, video_url="https://sliq.example/x.m3u8")) is None


def test_value_tier_puts_titled_person_names_first():
    roster = [{"full_name": "John Dismang", "chamber": "S"}]
    row = lambda tok, ctx: SimpleNamespace(raw_token=tok, context=ctx, candidates=None)  # noqa: E731
    leg = {"source": "legislator", "text": "Dismang"}
    kw = {"roster": roster, "witness_names": [], "names": {"john", "dismang"}}
    titled = row("Senator Dismant", "thank you Senator Dismant")
    titled.candidates = [leg]
    assert swipe.entity_value_tier(titled, leg, **kw) == 0
    plain = row("Dismont", "and Dismont said")
    plain.candidates = [leg]
    assert swipe.entity_value_tier(plain, leg, **kw) == 1
    term = row("Arkansas Towing", "the Arkansas Towing board")
    term.candidates = [{"source": "lexicon", "text": "Arkansas Code"}]
    assert swipe.entity_value_tier(term, term.candidates[0], **kw) == 3  # keep-as-heard-terms-v1


def test_group_key_depends_on_the_segment_set():
    a = swipe._group_key("h", "Irby", "Kirby", [3, 1])
    assert a == swipe._group_key("h", "Irby", "Kirby", [1, 3])
    assert a != swipe._group_key("h", "Irby", "Kirby", [1, 3, 5])
    assert a.startswith("textg:h:Irby:Kirby:")
