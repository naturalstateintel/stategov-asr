"""Pure-function tests for arkleg_photo_url (deterministic portrait URLs)."""

from __future__ import annotations

from legtrack_media.platform import ARKLEG_PHOTO_BIENNIUM, arkleg_photo_url


def test_house_member_url():
    assert arkleg_photo_url("533", "H") == (
        f"https://arkleg.state.ar.us/Content/photos/{ARKLEG_PHOTO_BIENNIUM}/House/533_lg.jpg"
    )


def test_senate_member_url():
    assert arkleg_photo_url("401", "S") == (
        f"https://arkleg.state.ar.us/Content/photos/{ARKLEG_PHOTO_BIENNIUM}/Senate/401_lg.jpg"
    )


def test_full_word_and_case_insensitive_chamber():
    assert "/House/" in (arkleg_photo_url("12", "house") or "")
    assert "/Senate/" in (arkleg_photo_url("12", "Senate") or "")


def test_none_when_unbuildable():
    assert arkleg_photo_url(None, "H") is None  # no member id
    assert arkleg_photo_url("533", None) is None  # no chamber
    assert arkleg_photo_url("533", "X") is None  # unknown chamber
    assert arkleg_photo_url("", "H") is None  # empty id
