"""SLIQ GetNewData parser — pure-function tests (no network, no DB).

Exercises the witness extraction (child nodes), the top-level agenda filter, the
chapter timeline + baseline, and status parsing against a captured-shape fixture.
"""

from __future__ import annotations

from legtrack_media.sliq import (
    bill_number,
    chapter_baseline_ms,
    chapter_timeline,
    is_top_level_node,
    parse_get_new_data,
    parse_status,
    parse_witnesses,
    top_level_agenda_items,
)


def _fixture() -> list:
    """An 8-slot GetNewData-shaped array.

    Slot 0 carries textTags (TITLE/LOCATION/MEETINGSTATUS); slot 1 is the agenda
    node list mixing top-level items (parentKey '-1') and witness child nodes
    (parentKey != '-1'), each with a startTime a few seconds after its parent.
    """
    slot0 = {
        "textTags": {
            "TITLE": {"text": "Aging, Children & Youth Committee"},
            "LOCATION": {"text": "Room A"},
            "MEETINGSTATUS": {"text": "-1"},  # ended
        }
    }
    agenda = [
        {"parentKey": "-1", "text": "A. Call to Order", "startTime": "2026-06-03T09:00:00"},
        {"parentKey": "-1", "text": "HB1050 DHS DCFS Update", "startTime": "2026-06-03T09:05:00"},
        # witness child of HB1050 item
        {"parentKey": "k1", "text": "- Tiffany Wright, Director, DCFS", "startTime": "2026-06-03T09:05:30"},
        # name-only witness (no comma)
        {"parentKey": "k1", "text": "- John Q Public", "startTime": "2026-06-03T09:06:00"},
        # witness with org spanning extra commas
        {"parentKey": "k1", "text": "- Jane Roe, Counsel, Dept of Health, Little Rock", "startTime": "2026-06-03T09:07:00"},
        {"parentKey": "-1", "text": "C. Adjournment", "startTime": "2026-06-03T10:00:00"},
        # an upcoming top-level node (never reached → no startTime)
        {"parentKey": "-1", "text": "D. Future Item", "startTime": None},
    ]
    # 8 slots total; the rest are irrelevant to the parser.
    return [slot0, agenda, {}, {}, {}, {}, {}, {}]


def test_bill_number_parses_leading_measure() -> None:
    assert bill_number("HB1050 DHS DCFS Update") == "HB1050"
    assert bill_number("A. Call to Order") is None


def test_is_top_level_node() -> None:
    assert is_top_level_node({"parentKey": "-1"})
    assert is_top_level_node({"parentKey": -1})
    assert is_top_level_node({"parentKey": ""})
    assert is_top_level_node({})  # missing → treated as top-level
    assert not is_top_level_node({"parentKey": "k1"})


def test_top_level_agenda_items_excludes_children() -> None:
    items = top_level_agenda_items(_fixture())
    texts = [i["text"] for i in items]
    assert "HB1050 DHS DCFS Update" in texts
    assert "D. Future Item" in texts
    # No witness child text leaks into the top-level list.
    assert all("Tiffany Wright" not in t for t in texts)
    # The future item has no startTime.
    future = next(i for i in items if i["text"] == "D. Future Item")
    assert future["start_time"] is None
    # Bill parsed + label cleaned of the enumerator.
    bill_item = next(i for i in items if i["text"].startswith("HB1050"))
    assert bill_item["bill"] == "HB1050"


def test_parse_witnesses_extracts_child_nodes() -> None:
    witnesses = parse_witnesses(_fixture())
    # Three witness child nodes; the top-level items are excluded.
    assert len(witnesses) == 3
    names = [w["name"] for w in witnesses]
    assert names == ["Tiffany Wright", "John Q Public", "Jane Roe"]


def test_parse_witnesses_splits_name_title_org() -> None:
    witnesses = parse_witnesses(_fixture())
    wright = witnesses[0]
    assert wright["name"] == "Tiffany Wright"
    assert wright["title"] == "Director"
    assert wright["org"] == "DCFS"
    # The leading bullet is stripped; raw_text is preserved verbatim.
    assert wright["raw_text"] == "- Tiffany Wright, Director, DCFS"


def test_parse_witnesses_name_only_node() -> None:
    witnesses = parse_witnesses(_fixture())
    public = witnesses[1]
    assert public["name"] == "John Q Public"
    assert public["title"] is None
    assert public["org"] is None


def test_parse_witnesses_org_collapses_extra_commas() -> None:
    witnesses = parse_witnesses(_fixture())
    roe = witnesses[2]
    assert roe["name"] == "Jane Roe"
    assert roe["title"] == "Counsel"
    # Everything after the title collapses into org.
    assert roe["org"] == "Dept of Health, Little Rock"


def test_parse_witnesses_keeps_numbered_witnesses_drops_reports() -> None:
    # Real shape from hearings 31411/31418: clerks number BOTH witnesses and
    # sub-reports. The leading number must NOT decide — only the name slot does.
    # Witnesses keep (enumerator stripped); report-title rows drop (hide-not-fake,
    # but biased to never lose a real person).
    data = [
        {"textTags": {}},
        [
            {"parentKey": "-1", "text": "D. DHS, DCFS", "startTime": "2026-06-03T09:00:00"},
            {"parentKey": "kd", "text": "1. Ashley Davis, Director, ASBN, ADH", "startTime": "2026-06-03T09:00:30"},
            {"parentKey": "kd", "text": "3. Chief Danny Baker, Chief of Police, Fort Smith Police Department", "startTime": "2026-06-03T09:01:00"},
            {"parentKey": "kd", "text": "1. Quarterly Performance Report, October 1 - December 31, 2025", "startTime": "2026-06-03T09:02:00"},
            {"parentKey": "kd", "text": "3. Biannual Overturned Investigations Report", "startTime": "2026-06-03T09:03:00"},
        ],
        {}, {}, {}, {}, {}, {},
    ]
    witnesses = parse_witnesses(data)
    names = [w["name"] for w in witnesses]
    # numbered witnesses kept with the enumerator stripped; report rows dropped.
    assert names == ["Ashley Davis", "Chief Danny Baker"]
    assert witnesses[0]["title"] == "Director"
    assert witnesses[0]["org"] == "ASBN, ADH"


def test_parse_witnesses_splits_an_org_typed_before_the_person() -> None:
    # Real shape from the 2026-10-21 Executive Subcommittee agenda: the org, a dash,
    # an honorific, then the name and a title that itself holds commas.
    data = [
        {"textTags": {}},
        [
            {"parentKey": "-1", "text": "A. School waivers", "startTime": "2026-10-21T10:45:00"},
            {"parentKey": "ka", "text": "1. Huntsville School District - Mr. Bailey Cotton, Director of Facilities, "
                                        "Safety, and Technology", "startTime": "2026-10-21T10:46:00"},
            {"parentKey": "ka", "text": "DFA - Revenue Services Division", "startTime": "2026-10-21T10:47:00"},
        ],
        {}, {}, {}, {}, {}, {},
    ]
    cotton, dfa = parse_witnesses(data)
    assert cotton["name"] == "Bailey Cotton"
    assert cotton["title"] == "Director of Facilities, Safety, and Technology"
    assert cotton["org"] == "Huntsville School District"
    # No honorific after the dash: an agency name, kept as typed.
    assert dfa["name"] == "DFA - Revenue Services Division"


def test_parse_witnesses_drops_bill_measure_rows() -> None:
    # Bill-heavy agendas (Revenue & Taxation, Judiciary) list MEASURES as child
    # nodes. They must NOT parse as witnesses — the comma-split otherwise files
    # "ISP 2025-069 by Representative Perry …" as a phantom speaker. Real
    # witnesses on the same agenda are still kept.
    data = [
        {"textTags": {}},
        [
            {"parentKey": "-1", "text": "A. Revenue & Taxation", "startTime": "2026-06-03T09:00:00"},
            {
                "parentKey": "ka",
                "text": (
                    "ISP 2025-069 by Representative Perry – An act to amend the law "
                    "concerning trailers and semitrailers, as affirmed by referred Act 19 of 1958"
                ),
                "startTime": "2026-06-03T09:00:30",
            },
            {
                "parentKey": "ka",
                "text": "ISP 2025-071 by Representative Ray, To phase out the Soft Drink Tax",
                "startTime": "2026-06-03T09:01:00",
            },
            {"parentKey": "ka", "text": "HB1234 by Representative Smith", "startTime": "2026-06-03T09:02:00"},
            {"parentKey": "ka", "text": "- Larry Walther, Secretary, DFA", "startTime": "2026-06-03T09:03:00"},
        ],
        {}, {}, {}, {}, {}, {},
    ]
    witnesses = parse_witnesses(data)
    names = [w["name"] for w in witnesses]
    # All three measure rows dropped; the real witness kept.
    assert names == ["Larry Walther"]


def test_parse_witnesses_dedupes_across_agenda_items() -> None:
    # The same witness presenting under two agenda items (the second carrying a
    # trailing "[Exhibits …]" ref) collapses to ONE row; raw_text stays verbatim
    # on the first occurrence.
    data = [
        {"textTags": {}},
        [
            {"parentKey": "-1", "text": "C. DCFS Update", "startTime": "2026-06-03T09:00:00"},
            {"parentKey": "kc", "text": "- Tiffany Wright, Director, DCFS", "startTime": "2026-06-03T09:00:30"},
            {"parentKey": "-1", "text": "D. DCFS Reports", "startTime": "2026-06-03T09:05:00"},
            {"parentKey": "kd", "text": "- Tiffany Wright, Director, DCFS [Exhibits D1-D3]", "startTime": "2026-06-03T09:05:30"},
            {"parentKey": "kd", "text": "- Elizabeth Pulley, Executive Director, Children's Advocacy Centers of Arkansas", "startTime": "2026-06-03T09:06:00"},
        ],
        {}, {}, {}, {}, {}, {},
    ]
    witnesses = parse_witnesses(data)
    names = [w["name"] for w in witnesses]
    assert names == ["Tiffany Wright", "Elizabeth Pulley"]
    wright = witnesses[0]
    assert wright["org"] == "DCFS"  # bracket ref stripped for the parsed org
    assert wright["raw_text"] == "- Tiffany Wright, Director, DCFS"  # verbatim first node


def test_parse_witnesses_start_seconds_offset_from_baseline() -> None:
    witnesses = parse_witnesses(_fixture())
    # Baseline is the first reached top-level item (09:00:00). Wright is at
    # 09:05:30 → 330s after baseline.
    assert witnesses[0]["start_seconds"] == 330
    assert witnesses[1]["start_seconds"] == 360


def test_parse_witnesses_null_start_when_no_start_time() -> None:
    # A witness node with no startTime → start_seconds None.
    data = [
        {"textTags": {}},
        [
            {"parentKey": "-1", "text": "A. Item", "startTime": "2026-06-03T09:00:00"},
            {"parentKey": "k1", "text": "- Anon Witness", "startTime": None},
        ],
    ]
    witnesses = parse_witnesses(data)
    assert len(witnesses) == 1
    assert witnesses[0]["start_seconds"] is None


def test_chapter_baseline_is_earliest_reached_top_level() -> None:
    base = chapter_baseline_ms(_fixture())
    assert base is not None
    # Witness offsets are measured from this; the call-to-order item is earliest.


def test_chapter_timeline_offsets_and_order() -> None:
    chapters = chapter_timeline(_fixture())
    # Three reached top-level items (call to order, HB1050, adjournment); the
    # unreached "D. Future Item" is excluded.
    labels = [c["label"] for c in chapters]
    # The leading enumerator ("A. ") is stripped; a bill number is NOT (it's
    # parsed separately into `bill`), matching the TS cleanChapterLabel port.
    assert "Call to Order" in labels
    assert "HB1050 DHS DCFS Update" in labels
    # First chapter offset is 0; chapters are chronological.
    assert chapters[0]["offset_seconds"] == 0
    offsets = [c["offset_seconds"] for c in chapters]
    assert offsets == sorted(offsets)
    # HB1050 at 09:05 → 300s after the 09:00 baseline.
    hb = next(c for c in chapters if c["bill"] == "HB1050")
    assert hb["offset_seconds"] == 300


def test_parse_status() -> None:
    assert parse_status({"textTags": {"MEETINGSTATUS": {"text": "-1"}}}) == "ended"
    assert parse_status({"textTags": {"MEETINGSTATUS": {"text": "-3"}}}) == "cancelled"
    assert parse_status({"textTags": {"MEETINGSTATUS": {"text": "5"}}}) == "live"
    assert parse_status({"textTags": {"MEETINGSTATUS": {"text": "0"}}}) == "not-started"
    # Empty/missing must be unknown, NOT coerced to not-started.
    assert parse_status({"textTags": {"MEETINGSTATUS": {"text": ""}}}) == "unknown"
    assert parse_status({"textTags": {}}) == "unknown"
    assert parse_status({}) == "unknown"


def test_parse_get_new_data_snapshot() -> None:
    snap = parse_get_new_data("31418", _fixture())
    assert snap["content_id"] == "31418"
    assert snap["title"] == "Aging, Children & Youth Committee"
    assert snap["location"] == "Room A"
    assert snap["status"] == "ended"
    assert len(snap["witnesses"]) == 3
    assert len(snap["chapters"]) == 3  # reached top-level items only
    # agenda includes the unreached item; witnesses are not in agenda.
    assert any(i["text"] == "D. Future Item" for i in snap["agenda"])


def test_parse_get_new_data_handles_empty() -> None:
    snap = parse_get_new_data("0", [])
    assert snap["title"] == "(untitled)"
    assert snap["witnesses"] == []
    assert snap["chapters"] == []
    assert snap["agenda"] == []
    # Garbage input must not raise.
    assert parse_get_new_data("0", None)["witnesses"] == []
