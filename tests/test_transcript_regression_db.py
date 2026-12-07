"""Story 1.4: the transcript surface is byte-for-byte what it was before epic 1.

Epic 1 removed speaker identity from every public unit of speech. Its own
requirement is that "transcript quality is unchanged" — text verbatim,
timestamps intact, search returning the same hits. Until this module existed
that claim rested on reading the diff. Here it rests on a capture of what the
API REALLY served at `c5cf164`, the last revision before the epic, replayed
against HEAD from an identical seed.

Two kinds of assertion live here, and both are needed:

* the BASELINE COMPARISON proves nothing changed. It cannot prove anything is
  right — a bug faithfully preserved compares equal.
* the DIRECT assertions prove what is served is actually correct against the
  seed's own strings. They cannot prove nothing else moved.

The permitted delta is stated as DATA (`ALLOWED_*` below) rather than prose,
because "only speaker identity fields differ" is the entire claim of the epic. A
future story that legitimately changes the public transcript shape has to come
here and amend the set consciously, and regenerate the artifact.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres).

    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_test \
        uv run pytest tests/test_transcript_regression_db.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.regression.capture_public_payloads import (
    HEARING_A_DATE,
    HEARING_A_ID,
    HEARING_B_DATE,
    PUBLIC,
    SEG_A0,
    SEG_A1,
    SEG_A2,
    SEG_A3,
    SEG_C0,
    capture,
    offline_platform,
    seed,
)

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

BASELINE_PATH = Path(__file__).parent / "regression" / "baseline-c5cf164.json"

# The only differences epic 1 is allowed to have made to a served payload.
#
# Removals, and only on a unit of speech (a segment, a turn, a search hit).
# Story 1.3 removed all six from segments; turns never carried `confidence` and
# search hits never carried the two external-speaker keys, so this is the union
# and a subset of it disappearing from any one collection is expected.
#
# Four of the six ARE speaker identity. `confidence` and `source_method` are
# not — they are the ASR/derivation metadata that only existed to qualify an
# attribution, and epic 1 removed them because the attribution they qualified is
# gone. They sit in the same set because the epic's permitted delta is the same
# for both: may disappear, may never come back. A future story that wants to
# serve segment `confidence` on its own merits amends this set deliberately,
# which is the point of stating it as data.
#
# `frozenset`, not `set`: these are the defaults of `_diff`'s allowlist
# parameters, and the whole reason those are parameters is that a test must
# never be able to mutate the permitted delta the rest of the run shares.
ALLOWED_SPEECH_UNIT_REMOVALS = frozenset(
    {
        "legislator_id",
        "legislator_name",
        "external_speaker_id",
        "speaker_display_name",
        "confidence",
        "source_method",
    }
)
# Additions, and only on the transcript envelope. Story 1.2's hearing-level
# scheduled facts: chair as of the hearing's date, per-agenda-item presenting
# sponsor. Facts about the RECORD, never about a voice.
# 2026-11-17: `transcript_provisional`, whether the segments are the live capture's
# provisional text (live_provisional.py). Also a fact about the record.
ALLOWED_ENVELOPE_ADDITIONS = frozenset({"chaired_by", "agenda", "transcript_provisional"})
# D16b (2026-10-19): a transcript segment or turn may gain `speaker`, the one
# published identity field (a person's label or a v2 auto-tier name, else null).
# Never a search hit: nothing may be added to a search response.
ALLOWED_TRANSCRIPT_UNIT_ADDITIONS = frozenset({"speaker"})
TRANSCRIPT_UNIT_COLLECTIONS = {"segments", "turns"}
# Which captured payloads are transcript envelopes (the search payloads are NOT
# — nothing may be added to a search response, so their roots stay strict).
ENVELOPE_PAYLOADS = {"transcript_raw", "transcript_turns"}
SPEECH_UNIT_COLLECTIONS = {"segments", "turns", "hits"}


@pytest.fixture
async def engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base

    eng = create_async_engine(DB_URL, future=True)
    async with eng.begin() as conn:
        # DROP first. The seed uses fixed primary keys, so rows left behind by
        # an interrupted previous run would surface as an opaque UniqueViolation
        # inside `seed()` rather than as "the last run did not clean up".
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield eng
    finally:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await eng.dispose()


@pytest.fixture
async def client(engine):
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from legtrack_media.db import get_session
    from legtrack_media.main import app

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session

    transport = ASGITransport(app=app)
    try:
        # `app` is module-level and shared with every other test module, so the
        # override MUST come back off even if the client's `__aexit__` raises —
        # otherwise one failure here silently repoints the rest of the suite at
        # this fixture's (by then disposed) engine.
        async with AsyncClient(transport=transport, base_url="http://t") as c:
            yield c, factory
    finally:
        app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def offline():
    """No network, at either revision. HEAD's `get_transcript` calls
    `load_hearing_attribution`, which does live platform reads; without this the
    HEAD capture would depend on production and stop being comparable to a
    baseline taken offline."""
    with offline_platform() as attempts:
        yield attempts


@pytest.fixture
async def captured(client):
    """The HEAD capture, from the exact seed the baseline was taken from."""
    c, factory = client
    await seed(factory)
    return await capture(c)


@pytest.fixture(scope="module")
def baseline() -> dict:
    """Loaded through the no-DB module's hardened reader, so a missing,
    truncated or malformed artifact fails with the regeneration pointer here
    too. Reading it raw meant every test in this module ERRORed in fixture
    setup with a bare FileNotFoundError while the carefully-worded message sat
    unused in the other file. Imported inside the fixture, not at module level,
    so the always-running module keeps no import-time dependency on this one."""
    from tests.test_transcript_regression import _baseline

    return _baseline()["payloads"]


def _fmt(path: list) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out


def _kind(path: list) -> str | None:
    """What sort of node this path points at, for allowlist purposes.

    Deliberately narrow. `confidence` also appears inside a segment's per-word
    ASR list, and a per-word key vanishing is NOT a speaker-identity removal —
    scoping to the direct children of a speech-unit collection is what stops the
    allowlist quietly covering it.
    """
    if len(path) == 1 and path[0] in ENVELOPE_PAYLOADS:
        return "envelope"
    if len(path) >= 3 and isinstance(path[-1], int) and path[-2] in SPEECH_UNIT_COLLECTIONS:
        return "speech_unit"
    return None


def _diff(
    before,
    after,
    path: list,
    problems: list[str],
    speech_unit_removals: frozenset[str] | set[str] = ALLOWED_SPEECH_UNIT_REMOVALS,
    envelope_additions: frozenset[str] | set[str] = ALLOWED_ENVELOPE_ADDITIONS,
) -> None:
    """Deep-compare two captures, collecting every difference outside the
    allowlist. Collects rather than raises so a failure reports the whole delta
    instead of whichever one the walk happened to reach first.

    The two allowlists are PARAMETERS, not module lookups, so a test that wants
    to prove the allowlist is load-bearing can narrow it for one call instead of
    rebinding a module global that every other test in the run shares.
    """
    kw = {
        "speech_unit_removals": speech_unit_removals,
        "envelope_additions": envelope_additions,
    }
    if isinstance(before, dict) and isinstance(after, dict):
        kind = _kind(path)
        removed = set(before) - set(after)
        added = set(after) - set(before)
        present_identity: set[str] = set()
        if kind == "speech_unit":
            removed -= speech_unit_removals
            # The allowlist permits an identity key to DISAPPEAR. It never
            # permits one to be PRESENT. This clause is what makes the guard
            # real: because the capture is offline, `legislator_name` and
            # `speaker_display_name` are null in the baseline for every
            # attributed row, so a HEAD payload still carrying
            # `"legislator_name": null` would compare deep-equal and the walk
            # would report nothing — while in production, with the platform
            # reachable, that same field prints a real name.
            present_identity = {k for k in speech_unit_removals if k in after}
            added -= present_identity
            if path[-2] in TRANSCRIPT_UNIT_COLLECTIONS:
                added -= ALLOWED_TRANSCRIPT_UNIT_ADDITIONS
        elif kind == "envelope":
            added -= envelope_additions
        for key in sorted(removed):
            problems.append(f"{_fmt(path)}: key {key!r} REMOVED (not in the allowlist)")
        for key in sorted(added):
            problems.append(f"{_fmt(path)}: key {key!r} ADDED (not in the allowlist)")
        for key in sorted(present_identity):
            problems.append(
                f"{_fmt(path)}: suppressed key {key!r} is PRESENT on the HEAD side "
                f"(value {after[key]!r}) — the allowlist permits removal only"
            )
        for key in sorted(set(before) & set(after)):
            _diff(before[key], after[key], [*path, key], problems, **kw)
        return

    if isinstance(before, list) and isinstance(after, list):
        # Length AND order are part of the contract: search parity is about the
        # ordered hit list, not a count.
        if len(before) != len(after):
            problems.append(f"{_fmt(path)}: length {len(before)} -> {len(after)}")
            return
        for i, (b, a) in enumerate(zip(before, after, strict=True)):
            _diff(b, a, [*path, i], problems, **kw)
        return

    # Type as well as value: `4000` and `4000.0` compare equal in Python, and so
    # do `0` and `False`. A served int quietly becoming a float is a contract
    # change a JSON consumer can see, so it must not slip through as "equal".
    if before != after or type(before) is not type(after):
        problems.append(f"{_fmt(path)}: {before!r} -> {after!r}")


async def test_matches_pre_epic_baseline(captured, baseline):
    """The whole story in one assertion: HEAD serves what `c5cf164` served,
    minus speaker identity on units of speech, plus story 1.2's hearing-level
    facts on the envelope. Anything else is a regression."""
    problems: list[str] = []
    assert set(captured) == set(baseline), "captured a different set of payloads"
    for key in sorted(baseline):
        _diff(baseline[key], captured[key], [key], problems)
    assert not problems, "public transcript payload changed outside the allowlist:\n" + "\n".join(
        problems
    )


async def test_allowlist_is_load_bearing(captured, baseline):
    """The comparison above passes; prove it passes for a REASON.

    With `chaired_by` withheld from the permitted additions, the same walk must
    fail. Without this, an allowlist that accidentally swallowed everything
    would look exactly like a clean run.

    Narrowed by ARGUMENT, not by rebinding the module global: a global that a
    test mutates is a global another test can observe mid-mutation, and this
    module's whole job is to be trustworthy.
    """
    problems: list[str] = []
    for key in sorted(baseline):
        _diff(
            baseline[key],
            captured[key],
            [key],
            problems,
            envelope_additions=ALLOWED_ENVELOPE_ADDITIONS - {"chaired_by"},
        )
    assert any("chaired_by" in p and "ADDED" in p for p in problems), problems


async def test_a_reintroduced_identity_field_would_fail_the_comparison(captured, baseline):
    """The other direction of the guard. If a future `src/` edit put
    `speaker_display_name` back onto the public segment model, the comparison
    must go red on an unexpected ADDED key — an allowlist of REMOVALS must not
    be readable as "identity keys are fine either way".

    Simulated on a copy of the real capture rather than by editing `src/`: this
    story changes no behaviour, and a test that needed a code change to prove
    itself could not run.
    """
    import copy

    tampered = copy.deepcopy(captured)
    tampered["transcript_raw"]["segments"][0]["speaker_display_name"] = "Clarke Tucker"
    problems: list[str] = []
    _diff(baseline["transcript_raw"], tampered["transcript_raw"], ["transcript_raw"], problems)
    # Reported as PRESENT rather than as an added key, because `c5cf164`
    # carried the field too. Either way it is red, which is the point: the
    # allowlist permits these keys to DISAPPEAR, never to come back.
    assert any("speaker_display_name" in p and "PRESENT" in p for p in problems), problems

    # An identity field arriving under a NEW name — the shape a workaround would
    # actually take — is caught as an unexpected addition.
    tampered_new = copy.deepcopy(captured)
    tampered_new["transcript_raw"]["segments"][0]["speaker_name_v2"] = "Clarke Tucker"
    problems_new: list[str] = []
    _diff(
        baseline["transcript_raw"],
        tampered_new["transcript_raw"],
        ["transcript_raw"],
        problems_new,
    )
    assert any("speaker_name_v2" in p and "ADDED" in p for p in problems_new), problems_new

    # And a change to the TEXT is caught as a value difference, not swallowed.
    tampered2 = copy.deepcopy(captured)
    tampered2["transcript_raw"]["segments"][1]["text"] = SEG_A1.replace("\n", " ")
    problems2: list[str] = []
    _diff(baseline["transcript_raw"], tampered2["transcript_raw"], ["transcript_raw"], problems2)
    assert any("segments[1].text" in p for p in problems2), problems2


async def test_a_reintroduced_identity_field_is_caught_even_when_its_value_is_null(
    captured, baseline
):
    """The hole a value-only comparison would leave, closed.

    This capture is deliberately OFFLINE, so the baseline's `legislator_name`
    and `speaker_display_name` are `null` on every attributed row. A HEAD
    payload that still carried `"legislator_name": null` would therefore be
    DEEP-EQUAL to the baseline and a value comparison would report nothing —
    while the same code, in production with the platform reachable, prints a
    real legislator's name. So presence of an identity key is itself the
    failure, independent of value, on every kind of speech unit.
    """
    import copy

    tampered = copy.deepcopy(captured)
    tampered["transcript_raw"]["segments"][0]["legislator_name"] = None
    tampered["transcript_turns"]["turns"][0]["legislator_name"] = None
    tampered["search_budget"]["hits"][0]["legislator_name"] = None

    # Sanity: each tampered node really is deep-equal to the baseline on value,
    # so nothing but the presence rule can be catching this.
    assert baseline["transcript_raw"]["segments"][0]["legislator_name"] is None
    assert baseline["transcript_turns"]["turns"][0]["legislator_name"] is None
    assert baseline["search_budget"]["hits"][0]["legislator_name"] is None

    for key, where in (
        ("transcript_raw", "segments[0]"),
        ("transcript_turns", "turns[0]"),
        ("search_budget", "hits[0]"),
    ):
        problems: list[str] = []
        _diff(baseline[key], tampered[key], [key], problems)
        assert any("legislator_name" in p and "PRESENT" in p and where in p for p in problems), (
            key,
            problems,
        )


async def test_identity_removal_is_what_actually_differs(captured, baseline):
    """State the delta positively, so the comparison cannot pass by both sides
    being empty. Every one of the six keys really was there before, and really
    is gone now."""
    before_seg = baseline["transcript_raw"]["segments"][0]
    after_seg = captured["transcript_raw"]["segments"][0]
    assert set(before_seg) >= ALLOWED_SPEECH_UNIT_REMOVALS
    assert not ALLOWED_SPEECH_UNIT_REMOVALS & set(after_seg)
    # The baseline really did resolve an external speaker's name onto a public
    # turn — the thing the epic exists to stop.
    assert baseline["transcript_turns"]["turns"][1]["speaker_display_name"] == "Steve Unger"
    assert "speaker_display_name" not in captured["transcript_turns"]["turns"][1]
    # And the envelope really did gain the two hearing-level fields.
    assert set(captured["transcript_raw"]) >= ALLOWED_ENVELOPE_ADDITIONS
    assert not ALLOWED_ENVELOPE_ADDITIONS & set(baseline["transcript_raw"])


async def test_hearing_attribution_is_unresolved_in_this_capture(captured, offline):
    """Story 1.2's fields must come back as "we could not establish it" rather
    than as a resolved name, or the capture is not comparable to a baseline
    taken offline.

    Be precise about WHY, because an earlier version of this docstring credited
    the stub and was wrong: the seed leaves `platform_scheduled_meeting_id` and
    `committee_id_ext` NULL, so `_read_agenda_items` and `_read_roster` both
    return before any I/O. These two fields would be None with the platform
    live, stubbed, or on fire — so the first two assertions alone prove nothing
    about being offline.

    The third one does. `offline` yields the record of every intercepted use of
    the httpx seam, and an EMPTY record is the real fact: this capture made no
    platform HTTP call at all, by any route, so nothing in it can vary with
    what production happened to answer.
    """
    assert captured["transcript_raw"]["chaired_by"] is None
    assert captured["transcript_raw"]["agenda"] is None
    assert offline == [], f"the capture used the httpx seam: {offline}"


# --- verbatim + timestamps --------------------------------------------------


async def test_segment_text_is_served_byte_for_byte(captured):
    """Against the seed's own strings, not against the baseline. Curly quotes,
    an em dash, an embedded newline, edge whitespace, non-Latin scripts and both
    SQL LIKE metacharacters all survive the round trip unchanged."""
    segs = captured["transcript_raw"]["segments"]
    assert [s["text"] for s in segs] == [SEG_A0, SEG_A1, SEG_A2, SEG_A3]
    assert [s["idx"] for s in segs] == [0, 1, 2, 3]
    assert captured["transcript_raw"]["segment_count"] == 4


async def test_a_legislators_own_name_is_still_in_the_words(captured):
    """Story 1.3 removed the FIELD, it never scrubbed the speech. A transcript
    that edited what was said would be a far worse trust failure than the label
    it replaced."""
    first = captured["transcript_raw"]["segments"][0]["text"]
    assert "Clarke Tucker" in first
    assert "legislator_name" not in captured["transcript_raw"]["segments"][0]


async def test_timestamps_round_trip_exactly(captured):
    segs = captured["transcript_raw"]["segments"]
    assert [(s["start_ms"], s["end_ms"]) for s in segs] == [
        (0, 4_000),
        (4_000, 8_000),
        (8_000, 12_000),
        (12_000, 16_000),
    ]
    # Per-word timings survive too — the sub-segment split snaps to them.
    words = segs[0]["words"]
    assert [(w["text"], w["start_ms"], w["end_ms"]) for w in words] == [
        ("Senator", 0, 400),
        ("Clarke", 400, 800),
    ]


async def test_turn_text_is_the_members_text_joined(captured):
    """Turn fidelity end to end (the pure version lives in the non-DB module):
    the served turn is exactly its members stripped and joined by one space,
    with a span equal to the members' outer bounds."""
    turns = captured["transcript_turns"]["turns"]
    assert len(turns) == 2
    assert turns[0]["text"] == f"{SEG_A0.strip()} {SEG_A1.strip()}"
    assert turns[1]["text"] == f"{SEG_A2.strip()} {SEG_A3.strip()}"
    assert [(t["start_ms"], t["end_ms"]) for t in turns] == [(0, 8_000), (8_000, 16_000)]
    assert [t["utterance_count"] for t in turns] == [2, 2]
    assert [t["turn_index"] for t in turns] == [0, 1]
    # Grouping still keys on the RETAINED internal attribution: turn 0 and turn
    # 1 split because the speakers differ, even though neither identity is
    # served. That is the proof suppression stayed at serve time.
    assert [t["diarization_label"] for t in turns] == ["A", "B"]


# --- search -----------------------------------------------------------------


def _hits(payload: dict) -> list[tuple[str | None, int]]:
    """`hearing_date` is None for the undated hearing — which is the single most
    load-bearing value in the ordering assertions, so the annotation says so."""
    return [(h["hearing_date"], h["segment_idx"]) for h in payload["hits"]]


async def test_search_returns_the_same_ordered_hits_as_before_the_epic(captured, baseline):
    """The result SET and its ORDER, not just the count. Three hearings — two
    dated, one undated — make `date DESC NULLS LAST, idx ASC` observable."""
    for key in ("search_budget", "search_budget_upper", "search_percent", "search_underscore"):
        assert _hits(captured[key]) == _hits(baseline[key]), key
        assert captured[key]["total"] == baseline[key]["total"], key
        assert [h["text"] for h in captured[key]["hits"]] == [
            h["text"] for h in baseline[key]["hits"]
        ], key

    a, b = str(HEARING_A_DATE), str(HEARING_B_DATE)
    assert _hits(captured["search_budget"]) == [(a, 0), (a, 1), (b, 0), (None, 0)]
    assert captured["search_budget"]["total"] == 4


async def test_search_puts_undated_hearings_last(captured):
    """`NULLS LAST` is a real, observable clause, not a decoration.

    Postgres sorts NULLs FIRST under `DESC` by default, so without
    `.nullslast()` in `public.py` the undated hearing's hit would lead the
    result set instead of trailing it. Asserted here with an explicit
    before/after position so deleting that call from the ordering turns this
    red rather than leaving the guard green.
    """
    hits = _hits(captured["search_budget"])
    # Length FIRST: a search regression down to zero hits (or to only the
    # undated one) would otherwise make the positional assertions below raise
    # IndexError, or pass vacuously on an empty `dates` list.
    assert len(hits) == 4, hits
    assert hits[-1] == (None, 0), hits
    assert captured["search_budget"]["hits"][-1]["text"] == SEG_C0
    # Everything before it is dated, in descending date order.
    dates = [d for d, _ in hits[:-1]]
    # Guard BEFORE the sort, not after: `sorted()` on a list containing None
    # raises TypeError, so ordering the clauses the other way turns a real
    # NULLS-LAST regression (2+ undated hits) into an unreadable traceback
    # instead of this assertion.
    assert None not in dates, hits
    assert dates == sorted(dates, reverse=True), hits


async def test_search_is_case_insensitive(captured):
    assert _hits(captured["search_budget"]) == _hits(captured["search_budget_upper"])
    assert captured["search_budget"]["total"] == captured["search_budget_upper"]["total"]
    assert captured["search_budget_upper"]["query"] == "BUDGET"


async def test_like_metacharacters_still_match_their_literal_segment(captured):
    """`%` and `_` are SQL LIKE metacharacters and the query is interpolated
    into an `ilike` pattern unescaped. The contract this story guards is that a
    caller searching `100%` gets the segment that says `100%` — it does.

    It ALSO gets `1000 requests`, and `line_item` also matches `lineXitem`,
    because the metacharacters are live. That is pre-existing behaviour,
    identical at `c5cf164` and HEAD (the comparison above proves it), and it is
    not this story's to change — but it is asserted here rather than glossed, so
    the guard describes what the API really does. Logged in deferred-work.md.

    NOTE for whoever picks that up: escaping the metacharacters is a deliberate
    behaviour change to a public endpoint, so it turns these assertions and the
    `search_percent` / `search_underscore` halves of the baseline comparison red
    BY DESIGN. That is a decision to make consciously, not a broken test — and
    the honest resolution is to amend this test and record the intended search
    delta alongside the allowlist, NOT to re-capture the artifact at HEAD, which
    would throw away the only pre-epic evidence this module has.
    """
    percent = captured["search_percent"]
    assert SEG_A2 in [h["text"] for h in percent["hits"]]
    assert _hits(percent) == [(str(HEARING_A_DATE), 2), (str(HEARING_B_DATE), 1)]

    underscore = captured["search_underscore"]
    assert SEG_A1 in [h["text"] for h in underscore["hits"]]
    assert _hits(underscore) == [(str(HEARING_A_DATE), 1), (str(HEARING_B_DATE), 1)]


async def test_search_hits_carry_the_stored_text_verbatim(captured):
    """A hit's `text` is the whole stored segment, not a snippet or a
    highlighted rewrite — the same string the transcript serves."""
    by_idx = {
        (h["hearing_date"], h["segment_idx"]): h["text"] for h in captured["search_budget"]["hits"]
    }
    assert by_idx[(str(HEARING_A_DATE), 0)] == SEG_A0
    assert by_idx[(str(HEARING_A_DATE), 1)] == SEG_A1


async def test_seeded_hearing_serves_at_its_fixed_id(client, captured):
    """Guards the harness itself: if the fixed UUIDs ever stopped being used,
    the capture would drift per run and the comparison would have to be
    loosened."""
    c, _ = client
    r = await c.get(f"{PUBLIC}/hearings/{HEARING_A_ID}/transcript")
    assert r.status_code == 200
    assert r.json()["hearing_id"] == str(HEARING_A_ID)
    assert r.json()["date"] == str(HEARING_A_DATE)
