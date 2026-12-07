"""Speaker-ID v2 agenda roster: member block parsing, pure."""
from __future__ import annotations

from legtrack_media.speakers.v2.agenda import agenda_roster

SEN = ["Ben Gilmore", "Reginald Murdock", "Matt Stone", "Mark Johnson", "Kim Hammer", "Dave Wallace",
       "Jim Petty", "Jim Dotson"]
REP = ["Sonia Eubanks Barker", "Jessie McGruder", "Mary Bentley", "Lincoln Barnett", "Richard Womack",
       "Lane Jean", "Cameron Cooper", "Rick Beck", "Robin Lundstrum"]
LEGS = ([{"id": f"s{i}", "full_name": n, "chamber": "senate"} for i, n in enumerate(SEN)]
        + [{"id": f"h{i}", "full_name": n, "chamber": "house"} for i, n in enumerate(REP)])
ID = {r["full_name"]: r["id"] for r in LEGS}

JBC = """JOINT BUDGET COMMITTEE
Sen. Ben Gilmore, Chair Rep. Sonia Eubanks Barker, Chair Rep. Jessie McGruder
Sen. Reginald Murdock, Vice-Chair Rep. Mary Bentley, Vice-Chair Rep. Lincoln Barnett

A. Call to Order
B. Report of the Subcommittee
   Sen. Matt Stone, Chair Rep. Rick Beck, Chair
"""

LJA = """Sen. Jim Petty
Senate Chair
Sen. Jim Dotson
Senate Vice Chair

Rep. Robin Lundstrum
House Chair

A G E N D A
Members
Senator Matt Stone, Chair
Senator Mark Johnson, Vice Chair
Senator Kim Hammer
Senator Dave Wallace

Representative Richard Womack, Chair Representative Lane Jean
Representative Cameron Cooper, Vice Chair Representative Rick Beck

A. Call to Order by Chair
"""


def test_abbreviated_block_stops_at_first_item():
    got = agenda_roster(JBC, LEGS)
    assert got[ID["Ben Gilmore"]] == "chair"
    assert got[ID["Sonia Eubanks Barker"]] == "chair"
    assert got[ID["Reginald Murdock"]] == "vice_chair"
    assert got[ID["Lincoln Barnett"]] == "member"
    assert ID["Matt Stone"] not in got and ID["Rick Beck"] not in got


def test_full_titles_and_letterhead_skipped():
    got = agenda_roster(LJA, LEGS)
    assert got[ID["Matt Stone"]] == "chair"
    assert got[ID["Mark Johnson"]] == "vice_chair"
    assert got[ID["Richard Womack"]] == "chair"
    assert got[ID["Lane Jean"]] == "member"
    assert got[ID["Cameron Cooper"]] == "vice_chair"
    # The parent committee's letterhead chairs are not this meeting's roster.
    assert not {ID["Jim Petty"], ID["Jim Dotson"], ID["Robin Lundstrum"]} & set(got)


def test_too_few_members_is_no_roster():
    assert agenda_roster("Sen. Ben Gilmore, Chair Rep. Mary Bentley\nA. Call to Order", LEGS) == {}
    assert agenda_roster(None, LEGS) == {}
