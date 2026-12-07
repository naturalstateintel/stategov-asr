"""Unit tests for hearing-level attribution — one per I/O matrix row.

Pure functions plus a monkeypatched loader: no DB, no network. These rows ARE
the story's trust surface. Every "omit" case below is a case where the record
is real but ambiguous, and where picking a plausible name would be a
fabrication, so each one asserts absence rather than a fallback.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pytest

import legtrack_media.platform as platform
from legtrack_media.hearing_attribution import (
    derive_hearing_attribution,
    load_hearing_attribution,
)

CHAIR_ID = "11111111-1111-1111-1111-111111111111"
MEMBER_ID = "22222222-2222-2222-2222-222222222222"
SPONSOR_ID = "33333333-3333-3333-3333-333333333333"
BILL_UUID = "44444444-4444-4444-4444-444444444444"
MEETING_UUID = "55555555-5555-5555-5555-555555555555"


def _member(role, name, legislator_id=MEMBER_ID, arkleg="1001"):
    return {
        "legislator_id": legislator_id,
        "arkleg_member_id": arkleg,
        "full_name": name,
        "party": "R",
        "chamber": "senate",
        "district": "12",
        "role": role,
    }


def _sponsor(sponsor_type, name, arkleg="2001"):
    return {
        "arkleg_member_id": arkleg,
        "full_name": name,
        "party": "D",
        "chamber": "house",
        "district": "7",
        "sponsor_type": sponsor_type,
    }


def _agenda_item(order=1, bill_uuid=BILL_UUID, subtitle="AN ACT TO ..."):
    bill = (
        {
            "id": bill_uuid,
            "bill_id": "HB1001",
            "title": "An act concerning trailers",
            "session_code": "2025R",
        }
        if bill_uuid
        else None
    )
    return {"item_order": order, "bill_subtitle": subtitle, "bill": bill}


class _FakeHearing:
    """Stand-in for the ORM row — the loader only reads five attributes."""

    def __init__(
        self,
        committee_id_ext="SEN-REV",
        hearing_date=date(2026, 3, 30),
        meeting_id=MEETING_UUID,
        jurisdiction="AR",
    ):
        self.id = "hearing-1"
        self.committee_id_ext = committee_id_ext
        self.date = hearing_date
        self.platform_scheduled_meeting_id = meeting_id
        self.jurisdiction = jurisdiction


# --- chair derivation ---------------------------------------------------------


def test_chair_resolves_from_single_chair_row():
    out = derive_hearing_attribution(
        [_member("chair", "Jonathan Dismang", CHAIR_ID), _member("member", "Ben Gilmore")],
        [],
        {},
        [],
    )
    assert out.chaired_by is not None
    assert out.chaired_by.full_name == "Jonathan Dismang"
    assert str(out.chaired_by.legislator_id) == CHAIR_ID
    assert out.chaired_by.arkleg_member_id == "1001"
    assert out.chaired_by.party == "R"
    assert out.chaired_by.chamber == "senate"
    assert out.chaired_by.district == "12"


def test_no_chair_in_roster_omits():
    out = derive_hearing_attribution([_member("member", "Ben Gilmore")], [], {}, [])
    assert out.chaired_by is None


def test_two_chairs_omits_rather_than_picking_one():
    out = derive_hearing_attribution(
        [_member("chair", "A Chair", CHAIR_ID), _member("chair", "B Chair", MEMBER_ID)],
        [],
        {},
        [],
    )
    assert out.chaired_by is None


def test_co_chairs_are_never_promoted_to_chair():
    out = derive_hearing_attribution(
        [_member("co_chair", "A Cochair"), _member("vice_chair", "B Vice")], [], {}, []
    )
    assert out.chaired_by is None


def test_empty_roster_omits_chair():
    assert derive_hearing_attribution([], [], {}, []).chaired_by is None


# --- presenting sponsor -------------------------------------------------------


def test_sponsor_resolves_and_binds_legislator_id():
    legislators = [{"id": SPONSOR_ID, "arkleg_member_id": "2001", "full_name": "Kim Hammer"}]
    out = derive_hearing_attribution(
        [],
        [_agenda_item()],
        {BILL_UUID: [_sponsor("primary", "Kim Hammer"), _sponsor("cosponsor", "Other", "9")]},
        legislators,
    )
    item = out.agenda[0]
    assert item.bill_id == "HB1001"
    assert item.bill_title == "An act concerning trailers"
    assert item.bill_subtitle == "AN ACT TO ..."
    assert item.presented_by is not None
    assert item.presented_by.full_name == "Kim Hammer"
    assert str(item.presented_by.legislator_id) == SPONSOR_ID


def test_two_primaries_omit_presenter_for_that_item():
    out = derive_hearing_attribution(
        [],
        [_agenda_item()],
        {BILL_UUID: [_sponsor("primary", "House Lead", "1"), _sponsor("primary", "Senate Lead", "2")]},
        [],
    )
    assert out.agenda[0].presented_by is None
    assert out.agenda[0].bill_id == "HB1001"


def test_no_sponsor_rows_still_serves_the_bill():
    out = derive_hearing_attribution([], [_agenda_item()], {BILL_UUID: []}, [])
    assert out.agenda[0].presented_by is None
    assert out.agenda[0].bill_id == "HB1001"
    assert out.agenda[0].bill_title == "An act concerning trailers"


def test_bill_less_agenda_item_keeps_order_and_subtitle():
    out = derive_hearing_attribution(
        [], [_agenda_item(order=3, bill_uuid=None, subtitle="Interim study")], {}, []
    )
    item = out.agenda[0]
    assert item.item_order == 3
    assert item.bill_subtitle == "Interim study"
    assert item.bill_id is None
    assert item.presented_by is None


def test_unreadable_bill_omits_presenter_but_keeps_item():
    """A bill missing from sponsors_by_bill is one whose read failed — the same
    answer as a bill with no sponsors, never a guess from a sibling item."""
    out = derive_hearing_attribution([], [_agenda_item()], {}, [])
    assert out.agenda[0].presented_by is None
    assert out.agenda[0].bill_id == "HB1001"


@pytest.mark.parametrize(
    "legislators",
    [
        [],
        [
            {"id": SPONSOR_ID, "arkleg_member_id": "2001"},
            {"id": CHAIR_ID, "arkleg_member_id": "2001"},
        ],
    ],
    ids=["no-match", "two-matches"],
)
def test_unresolvable_sponsor_id_keeps_name_drops_id(legislators):
    out = derive_hearing_attribution(
        [], [_agenda_item()], {BILL_UUID: [_sponsor("primary", "Kim Hammer")]}, legislators
    )
    assert out.agenda[0].presented_by.full_name == "Kim Hammer"
    assert out.agenda[0].presented_by.legislator_id is None


def test_agenda_order_is_preserved():
    out = derive_hearing_attribution(
        [],
        [_agenda_item(order=1, bill_uuid=None), _agenda_item(order=2), _agenda_item(order=3, bill_uuid=None)],
        {},
        [],
    )
    assert [i.item_order for i in out.agenda] == [1, 2, 3]


# --- loader: I/O plumbing + every failure path --------------------------------


@pytest.fixture
def fake_platform(monkeypatch):
    """Patch the three platform fetchers; record the roster call's arguments."""
    calls: dict[str, object] = {}

    async def fake_members(committee_id_ext, as_of=None, jurisdiction=None):
        calls["members"] = (committee_id_ext, as_of, jurisdiction)
        return [_member("chair", "Jonathan Dismang", CHAIR_ID)]

    async def fake_detail(meeting_id):
        calls["detail"] = meeting_id
        return {"agenda": [_agenda_item()]}

    async def fake_bill(bill_id):
        calls.setdefault("bills", []).append(bill_id)
        return {"sponsors": [_sponsor("primary", "Kim Hammer")]}

    async def fake_legislators(jurisdiction=None, force_refresh=False):
        calls["legislators"] = jurisdiction
        return [{"id": SPONSOR_ID, "arkleg_member_id": "2001", "full_name": "Kim Hammer"}]

    monkeypatch.setattr(platform, "get_committee_members", fake_members)
    monkeypatch.setattr(platform, "get_hearing_detail", fake_detail)
    monkeypatch.setattr(platform, "get_bill", fake_bill)
    monkeypatch.setattr(platform, "get_legislators", fake_legislators)
    return calls


async def test_loader_passes_as_of_and_jurisdiction(fake_platform):
    out = await load_hearing_attribution(_FakeHearing())
    assert fake_platform["members"] == ("SEN-REV", "2026-03-30", "AR")
    assert out.chaired_by.full_name == "Jonathan Dismang"
    assert out.agenda[0].presented_by.full_name == "Kim Hammer"
    assert fake_platform["legislators"] == "AR"


async def test_loader_skips_roster_call_without_committee_code(fake_platform):
    out = await load_hearing_attribution(_FakeHearing(committee_id_ext=None))
    assert "members" not in fake_platform
    assert out.chaired_by is None


async def test_loader_skips_roster_call_without_date(fake_platform):
    out = await load_hearing_attribution(_FakeHearing(hearing_date=None))
    assert "members" not in fake_platform
    assert out.chaired_by is None


async def test_loader_skips_hearing_call_when_unlinked(fake_platform):
    """No platform link means the agenda is UNKNOWN, not empty — an unlinked
    hearing that reported [] would be asserting a count nobody read."""
    out = await load_hearing_attribution(_FakeHearing(meeting_id=None))
    assert "detail" not in fake_platform
    assert out.agenda is None
    assert out.chaired_by is not None  # the chair half is independent


async def test_roster_404_omits_chair_without_falling_back(monkeypatch, fake_platform):
    """A 404 from the as-of roster surfaces as [] from the fetcher. The loader
    must NOT retry unscoped — 'the newest roster' is the fabrication being
    prevented."""
    seen: list[tuple] = []

    async def not_in_force(committee_id_ext, as_of=None, jurisdiction=None):
        seen.append((committee_id_ext, as_of, jurisdiction))
        return []

    monkeypatch.setattr(platform, "get_committee_members", not_in_force)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by is None
    assert seen == [("SEN-REV", "2026-03-30", "AR")]


async def test_meeting_with_no_agenda_yields_empty_agenda(monkeypatch, fake_platform):
    """The one case that legitimately serves []: platform answered, and the
    record shows no scheduled bills."""

    async def empty(meeting_id):
        return {"agenda": []}

    monkeypatch.setattr(platform, "get_hearing_detail", empty)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.agenda == []
    assert out.chaired_by is not None


async def test_hearing_detail_unavailable_yields_unknown_agenda(monkeypatch, fake_platform):
    async def missing(meeting_id):
        return None

    monkeypatch.setattr(platform, "get_hearing_detail", missing)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.agenda is None


async def test_one_bad_bill_does_not_sink_the_rest(monkeypatch, fake_platform):
    other_bill = "66666666-6666-6666-6666-666666666666"

    async def two_items(meeting_id):
        return {
            "agenda": [_agenda_item(order=1), _agenda_item(order=2, bill_uuid=other_bill)]
        }

    async def flaky_bill(bill_id):
        if bill_id == BILL_UUID:
            raise RuntimeError("boom")
        return {"sponsors": [_sponsor("primary", "Kim Hammer")]}

    monkeypatch.setattr(platform, "get_hearing_detail", two_items)
    monkeypatch.setattr(platform, "get_bill", flaky_bill)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.agenda[0].presented_by is None
    assert out.agenda[1].presented_by.full_name == "Kim Hammer"


async def test_platform_down_yields_empty_attribution(monkeypatch, fake_platform):
    async def boom(*args, **kwargs):
        raise RuntimeError("platform unreachable")

    monkeypatch.setattr(platform, "get_committee_members", boom)
    monkeypatch.setattr(platform, "get_hearing_detail", boom)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by is None
    assert out.agenda is None


async def test_malformed_payloads_do_not_raise(monkeypatch, fake_platform):
    """A junk agenda must not take the chair down with it. They are two
    independent facts read from two independent endpoints, and sharing one
    failure path would let a platform bug in one erase a fact we already hold."""

    async def junk_detail(meeting_id):
        return {"agenda": "not-a-list"}

    monkeypatch.setattr(platform, "get_hearing_detail", junk_detail)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.agenda is None
    assert out.chaired_by.full_name == "Jonathan Dismang"


async def test_broken_roster_does_not_discard_the_agenda(monkeypatch, fake_platform):
    """The other direction of the same isolation."""

    async def boom(committee_id_ext, as_of=None, jurisdiction=None):
        raise RuntimeError("roster exploded")

    monkeypatch.setattr(platform, "get_committee_members", boom)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by is None
    assert out.agenda[0].presented_by.full_name == "Kim Hammer"


async def test_loader_deduplicates_repeated_bills(monkeypatch, fake_platform):
    """Platform joins agenda items by (committee, date), so the same bill can
    land on more than one item. One bill is one fact and one read — duplicate
    concurrent reads also all miss the TTL cache, so they cost the most."""

    async def repeated(meeting_id):
        return {
            "agenda": [
                _agenda_item(order=1),
                _agenda_item(order=2),
                _agenda_item(order=3),
            ]
        }

    monkeypatch.setattr(platform, "get_hearing_detail", repeated)
    out = await load_hearing_attribution(_FakeHearing())
    assert fake_platform["bills"] == [BILL_UUID]
    assert [i.presented_by.full_name for i in out.agenda] == ["Kim Hammer"] * 3


async def test_loader_gives_up_on_a_slow_platform(monkeypatch, fake_platform):
    """The transcript is the product. A platform that hangs must cost the read a
    bounded wait, not the whole request, so the deadline degrades to the empty
    answer instead of holding a DB session open behind a stalled fetch."""
    import legtrack_media.hearing_attribution as ha

    async def slow(*args, **kwargs):
        await asyncio.sleep(5)
        return []

    monkeypatch.setattr(ha, "_OVERALL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(platform, "get_committee_members", slow)
    monkeypatch.setattr(platform, "get_hearing_detail", slow)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by is None
    assert out.agenda is None


async def test_a_late_deadline_keeps_the_facts_already_read(monkeypatch, fake_platform):
    """The deadline expiring in a LATER stage must not throw away a stage that
    already answered. A chair proven before the platform went slow is still a
    chair; discarding it would make the two facts stop failing independently at
    exactly the moment the platform is degraded."""
    import legtrack_media.hearing_attribution as ha

    async def slow_bill(bill_id):
        await asyncio.sleep(5)
        return {}

    monkeypatch.setattr(ha, "_OVERALL_TIMEOUT_SECONDS", 0.15)
    monkeypatch.setattr(platform, "get_bill", slow_bill)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by.full_name == "Jonathan Dismang"
    assert [i.bill_id for i in out.agenda] == ["HB1001"]
    assert out.agenda[0].presented_by is None


async def test_legislator_read_failure_costs_ids_not_names(monkeypatch, fake_platform):
    """The legislator list only turns a sponsor's arkleg id into a platform
    UUID. Its failure must cost that convenience id and nothing else — not the
    sponsor's name, and certainly not the chair."""

    async def boom(jurisdiction=None, force_refresh=False):
        raise RuntimeError("legislators unreachable")

    monkeypatch.setattr(platform, "get_legislators", boom)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by.full_name == "Jonathan Dismang"
    assert out.agenda[0].presented_by.full_name == "Kim Hammer"
    assert out.agenda[0].presented_by.legislator_id is None


async def test_a_derivation_failure_never_500s_the_transcript(monkeypatch, fake_platform):
    """The derivation is written to be total. This asserts the guarantee that
    holds even if it stops being: a bug in it degrades the two added fields, it
    does not take down the transcript they decorate."""
    import legtrack_media.hearing_attribution as ha

    def exploding(*args, **kwargs):
        raise RuntimeError("derivation bug")

    monkeypatch.setattr(ha, "derive_hearing_attribution", exploding)
    out = await load_hearing_attribution(_FakeHearing())
    assert out.chaired_by is None
    assert out.agenda is None


# --- provenance, hostile payloads, ordering -----------------------------------


def test_served_names_cite_the_record_they_came_from():
    """A label a consumer renders has to be traceable to the structured record
    it was read off, or nobody can adjudicate it later."""
    out = derive_hearing_attribution(
        [_member("chair", "Jonathan Dismang", CHAIR_ID)],
        [_agenda_item()],
        {BILL_UUID: [_sponsor("primary", "Kim Hammer")]},
        [],
    )
    assert out.chaired_by.source == "committee_roster"
    assert out.agenda[0].presented_by.source == "bill_sponsor"


def test_blank_chair_name_is_logged_not_silent(caplog):
    """An unnameable roster row and a roster with no chair produce the same
    null, so the difference has to live in the log."""
    with caplog.at_level("WARNING"):
        out = derive_hearing_attribution([_member("chair", "   ")], [], {}, [])
    assert out.chaired_by is None
    assert any("full_name" in r.getMessage() for r in caplog.records)


def test_ambiguity_warning_names_the_record(caplog):
    """A warning that cannot be traced to a hearing, committee or bill is
    unactionable in production: a count alone tells an on-call nothing."""
    with caplog.at_level("WARNING"):
        derive_hearing_attribution(
            [_member("chair", "A Chair", CHAIR_ID), _member("chair", "B Chair", MEMBER_ID)],
            [],
            {},
            [],
            "hearing-9",
        )
    assert any("hearing-9" in r.getMessage() for r in caplog.records)


def test_sponsor_ambiguity_warning_names_the_bill(caplog):
    with caplog.at_level("WARNING"):
        derive_hearing_attribution(
            [],
            [_agenda_item()],
            {BILL_UUID: [_sponsor("primary", "House Lead", "1"), _sponsor("primary", "Senate Lead", "2")]},
            [],
            "hearing-9",
        )
    assert any(BILL_UUID in r.getMessage() for r in caplog.records)


def test_ambiguous_resolution_never_falls_back_to_the_sponsor_row(caplog):
    """The caller's resolution is authoritative for a sponsor: 'resolved to
    nothing' must stay null even when the payload carries a stray id, or the
    documented 0-or-many rule quietly serves an unverified id."""
    row = _sponsor("primary", "Kim Hammer")
    row["legislator_id"] = SPONSOR_ID  # a stray id platform does not promise
    out = derive_hearing_attribution(
        [],
        [_agenda_item()],
        {BILL_UUID: [row]},
        [
            {"id": SPONSOR_ID, "arkleg_member_id": "2001"},
            {"id": CHAIR_ID, "arkleg_member_id": "2001"},
        ],
    )
    assert out.agenda[0].presented_by.full_name == "Kim Hammer"
    assert out.agenda[0].presented_by.legislator_id is None


@pytest.mark.parametrize(
    ("agenda_items", "expected"),
    [
        ("not-a-list", None),
        ({"agenda": 1}, None),
        ([None, "junk", 7], []),
        ([{"item_order": 1, "bill": "not-a-dict"}], [1]),
    ],
    ids=["non-list-agenda", "dict-agenda", "non-dict-items", "non-dict-bill"],
)
def test_hostile_agenda_payloads_are_skipped_not_raised(agenda_items, expected):
    """`derive_hearing_attribution` is documented pure, and it is fed by an
    external API — a half-migrated payload must be skipped, never raise into a
    transcript read. A shape we cannot read at all is unknown (None); rows we
    can read past are simply dropped."""
    out = derive_hearing_attribution([], agenda_items, {}, [])
    if expected is None:
        assert out.agenda is None
    else:
        assert [i.item_order for i in out.agenda] == expected
        assert all(i.presented_by is None for i in out.agenda)


def test_hostile_roster_rows_are_skipped():
    out = derive_hearing_attribution(
        [None, "junk", _member("chair", "Jonathan Dismang", CHAIR_ID)], [], {}, []
    )
    assert out.chaired_by.full_name == "Jonathan Dismang"


@pytest.mark.parametrize("bad_role", [5, ["chair"], {"role": "chair"}, True, None])
def test_a_non_string_role_is_skipped_not_raised(bad_role):
    """Totality means field TYPES too, not just row types. A role that is not a
    string used to raise AttributeError out of a function documented as pure —
    which took the agenda down with the chair."""
    roster = [
        {**_member("member", "Wrong Person", MEMBER_ID), "role": bad_role},
        _member("chair", "Jonathan Dismang", CHAIR_ID),
    ]
    out = derive_hearing_attribution(roster, [], {}, [])
    assert out.chaired_by.full_name == "Jonathan Dismang"


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("full_name", 123),
        ("full_name", ["Jonathan", "Dismang"]),
        ("district", 12),
        ("party", 1),
        ("chamber", []),
        ("arkleg_member_id", 1001),
        ("legislator_id", "not-a-uuid"),
        ("legislator_id", 7),
    ],
)
def test_a_wrong_typed_roster_field_never_raises(field, bad_value):
    """Every one of these used to escape as AttributeError or pydantic
    ValidationError. The chair is either served or omitted — never an
    exception, because the exception cost the agenda too."""
    row = {**_member("chair", "Jonathan Dismang", CHAIR_ID), field: bad_value}
    out = derive_hearing_attribution([row], [_agenda_item(bill_uuid=None)], {}, [])
    # The agenda survives regardless — that is the point of totality here.
    assert out.agenda is not None and len(out.agenda) == 1
    if field == "full_name":
        assert out.chaired_by is None  # no name is no fact
    else:
        assert out.chaired_by.full_name == "Jonathan Dismang"
        assert getattr(out.chaired_by, field) is None


def test_a_wrong_typed_sponsor_field_never_raises():
    """Same guarantee on the presenter path."""
    sponsor = {**_sponsor("primary", "Kim Hammer"), "district": 7}
    out = derive_hearing_attribution(
        [_member("chair", "Jonathan Dismang", CHAIR_ID)],
        [_agenda_item()],
        {BILL_UUID: [sponsor]},
        [],
    )
    assert out.chaired_by.full_name == "Jonathan Dismang"
    assert out.agenda[0].presented_by.full_name == "Kim Hammer"
    assert out.agenda[0].presented_by.district is None


def test_agenda_is_sorted_by_item_order():
    """The field promises agenda order, so the code owes it — not whatever order
    platform's query happened to return."""
    out = derive_hearing_attribution(
        [],
        [
            _agenda_item(order=3, bill_uuid=None),
            _agenda_item(order=1, bill_uuid=None),
            _agenda_item(order=2, bill_uuid=None),
        ],
        {},
        [],
    )
    assert [i.item_order for i in out.agenda] == [1, 2, 3]


def test_order_zero_is_not_treated_as_missing():
    """0 is a legitimate position platform can send. An ABSENT order is not
    turned into 0 — it stays null and sorts after the ordered items instead of
    jumping ahead of a real position 0."""
    out = derive_hearing_attribution(
        [],
        [_agenda_item(order=0, bill_uuid=None), _agenda_item(order=None, bill_uuid=None)],
        {},
        [],
    )
    assert [i.item_order for i in out.agenda] == [0, None]


def test_unordered_items_keep_arrival_order_behind_the_ordered_ones():
    """An order platform never sent must not become a position that outranks
    one it did. Unordered items hold the order the record listed them in."""
    out = derive_hearing_attribution(
        [],
        [
            _agenda_item(order=None, bill_uuid=None, subtitle="first-unordered"),
            _agenda_item(order=2, bill_uuid=None, subtitle="two"),
            _agenda_item(order=None, bill_uuid=None, subtitle="second-unordered"),
            _agenda_item(order=1, bill_uuid=None, subtitle="one"),
        ],
        {},
        [],
    )
    assert [i.bill_subtitle for i in out.agenda] == [
        "one",
        "two",
        "first-unordered",
        "second-unordered",
    ]


@pytest.mark.parametrize("bad_order", [True, False, "2", 1.5, [], None])
def test_non_int_order_is_null_not_zero(bad_order):
    """bool is an int subclass and a numeric string is not a number platform
    sent. Neither may be read as position 0."""
    out = derive_hearing_attribution(
        [], [_agenda_item(order=bad_order, bill_uuid=None)], {}, []
    )
    assert out.agenda[0].item_order is None


# --- the envelope fix on the fetcher itself -----------------------------------


async def test_get_committee_members_unwraps_the_envelope(monkeypatch):
    """Regression on the story-1.1 deferred bug: the endpoint returns an
    envelope, and reading it as a list silently iterated its KEYS."""
    import httpx

    platform._committee_members_cache.clear()
    captured: dict[str, object] = {}

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "committee_id": "c1",
                "committee_name": "Senate Revenue",
                "session_id": "s1",
                "session_code": "2025R",
                "members": [_member("chair", "Jonathan Dismang", CHAIR_ID)],
            }

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, params=None):
            captured["url"] = url
            captured["params"] = params
            return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    rows = await platform.get_committee_members("SEN-REV", as_of="2026-03-30", jurisdiction="ar")
    assert [r["full_name"] for r in rows] == ["Jonathan Dismang"]
    assert captured["params"] == {"as_of": "2026-03-30", "jurisdiction": "AR"}
    platform._committee_members_cache.clear()


async def test_committee_members_cache_is_keyed_by_date(monkeypatch):
    """Same committee, different as_of, is a different roster — never a hit."""
    import httpx

    platform._committee_members_cache.clear()
    seen: list[dict | None] = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, params=None):
            seen.append(params)

            class _R:
                status_code = 200

                @staticmethod
                def json():
                    return {"members": []}

            return _R()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    await platform.get_committee_members("SEN-REV", as_of="2026-03-30")
    await platform.get_committee_members("SEN-REV", as_of="2024-01-15")
    await platform.get_committee_members("SEN-REV", as_of="2026-03-30")
    assert len(seen) == 2  # third call is the cache hit for the first date
    platform._committee_members_cache.clear()


def test_caches_are_bounded():
    """These caches are keyed by things that grow forever (every meeting id,
    every bill id, committee x date x jurisdiction), so a long-lived process
    would otherwise hold one entry per record it ever served. The bound is the
    point; a re-fetch is the acceptable cost of it."""
    import time

    from legtrack_media.platform import _cache_put

    cache: dict[str, tuple[float, object]] = {}
    now = time.monotonic()
    for i in range(20):
        _cache_put(cache, f"k{i}", i, now + i, max_entries=5)
    assert len(cache) == 5
    # The survivors are the newest writes; the oldest were evicted first.
    assert set(cache) == {f"k{i}" for i in range(15, 20)}


def test_expired_entries_are_dropped_before_live_ones():
    """Expired rows are free to lose, so they go before anything still useful."""
    import time

    from legtrack_media.platform import _CACHE_TTL_SECONDS, _cache_put

    cache: dict[str, tuple[float, object]] = {}
    now = time.monotonic()
    for i in range(4):
        cache[f"stale{i}"] = (now - _CACHE_TTL_SECONDS - 1, i)
    for i in range(3):
        cache[f"fresh{i}"] = (now, i)
    _cache_put(cache, "new", 1, now, max_entries=5)
    assert not [k for k in cache if k.startswith("stale")]
    assert set(cache) == {"fresh0", "fresh1", "fresh2", "new"}
