"""Hearing-level attribution — the two facts the record actually proves.

A roster proves who held an office on a date. An agenda proves who was
scheduled to present a bill. Neither points at a voice, so both live on the
HEARING and its agenda items, never on a turn: a vice-chair presiding, or a
sponsor sending a proxy, is routine in Arkansas, and a turn-level label would
print a wrong name in a product whose whole pitch is cited trust.

The rule everywhere below is "exactly one or omit". Two chairs, two co-equal
primary sponsors, or no roster in force all collapse to the same answer: the
field is absent. Platform's own ``BillSummary.primary_sponsor`` shows the
tempting wrong answer (``func.min(full_name)``, i.e. an alphabetical winner
among co-equal House/Senate leads) — a name we could not defend if asked.

``derive_hearing_attribution`` is pure over already-fetched payloads, so the
whole edge-case matrix is testable with no network and no database.
``load_hearing_attribution`` is the thin I/O half and never raises.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from uuid import UUID

from .schemas import HearingAgendaItemOut, HearingRoleHolderOut

logger = logging.getLogger(__name__)

# This runs inline on the transcript read, which is the product's hot path and
# holds a DB session while it waits. A slow platform must degrade to the empty
# answer fast rather than hold the transcript hostage, so the whole loader lives
# under one deadline instead of summing the per-fetcher timeouts.
_OVERALL_TIMEOUT_SECONDS = 5.0

# Agendas are small (single digits of bills), but the fan-out is unbounded by
# anything we control, so cap the simultaneous bill reads we point at platform.
_BILL_FETCH_CONCURRENCY = 8

# Sentinel distinguishing "the caller did not resolve an id" (chair path: read
# it off the row) from "the caller resolved it to nothing" (sponsor path: an
# ambiguous resolution must stay null, never fall back to the row).
_UNRESOLVED = object()

# Which structured record a served name was read from. Values are part of the
# response contract (HearingRoleHolderOut.source).
SOURCE_COMMITTEE_ROSTER = "committee_roster"
SOURCE_BILL_SPONSOR = "bill_sponsor"


@dataclass
class HearingAttribution:
    """Everything this module contributes to a served hearing. The empty value
    is a valid, honest answer and is what every failure path returns.

    ``agenda`` is three-state, matching the response field: ``None`` means we
    could not establish the agenda, ``[]`` means the record shows no scheduled
    bills. A failure that reported ``[]`` would be asserting a count it never
    read."""

    chaired_by: HearingRoleHolderOut | None = None
    agenda: list[HearingAgendaItemOut] | None = None


def _text(row: dict, key: str) -> str:
    """A row field as trimmed text, or "" for anything that is not a string.

    Platform is an external API: a half-migrated or hostile payload can put an
    int, a list or a null where a name or a role belongs. Reading such a value
    as text is what turned this module's documented totality into an
    AttributeError, so every string read goes through here.
    """
    value = row.get(key)
    return value.strip() if isinstance(value, str) else ""


def _opt_text(row: dict, key: str) -> str | None:
    """Same guard for the optional descriptive fields, which are null-able."""
    return _text(row, key) or None


def _sole(rows: list[dict], key: str, value: str, context: str) -> dict | None:
    """The single row whose ``key`` equals ``value``, or None for 0 or 2+.

    The 2+ case is the whole point: it is a real record with a genuinely
    ambiguous answer, and any tiebreak we invent is a fabricated name.
    ``context`` names the record (hearing id, committee code, bill uuid) so a
    production warning can be traced back to one row instead of being an
    untraceable count.
    """
    matches = [
        r for r in rows if isinstance(r, dict) and _text(r, key).lower() == value
    ]
    if len(matches) != 1:
        if len(matches) > 1:
            logger.warning(
                "hearing attribution [%s]: %d rows with %s=%r — omitting rather than picking",
                context,
                len(matches),
                key,
                value,
            )
        return None
    return matches[0]


def _role_holder(
    row: dict,
    source: str,
    context: str,
    legislator_id: object = _UNRESOLVED,
) -> HearingRoleHolderOut | None:
    """Project a roster / sponsor row onto the served shape. A row with no name
    is not a fact we can state, so it yields nothing — and it says so, because
    a silently blanked chair is indistinguishable from a committee whose roster
    genuinely names none.

    ``legislator_id`` left unset means "read it off the row" (the roster row
    carries its own). Passed explicitly, it is authoritative even when it is
    None: the sponsor path resolves the id itself, and a resolution that came
    back ambiguous must stay null rather than fall back to whatever the payload
    happened to carry.
    """
    full_name = _text(row, "full_name")
    if not full_name:
        logger.warning(
            "hearing attribution [%s]: %s row has no full_name — omitting", context, source
        )
        return None
    resolved = row.get("legislator_id") if legislator_id is _UNRESOLVED else legislator_id
    try:
        return HearingRoleHolderOut(
            legislator_id=_as_uuid(resolved),
            arkleg_member_id=_opt_text(row, "arkleg_member_id"),
            full_name=full_name,
            party=_opt_text(row, "party"),
            chamber=_opt_text(row, "chamber"),
            district=_opt_text(row, "district"),
            source=source,
        )
    # Belt and braces behind the field guards above: this function is called
    # from a derivation documented as total, and a name we cannot project is
    # one we omit, not one that takes the other fact down with it.
    except Exception as exc:
        logger.warning(
            "hearing attribution [%s]: %s row %r could not be projected: %s",
            context,
            source,
            full_name,
            exc,
        )
        return None


def _as_uuid(value: object) -> UUID | None:
    """A legislator id only when it really is one. A malformed id is a null id
    with the name intact — the name is the fact, the id a convenience, and a
    junk id must not cost us the whole row."""
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return UUID(value.strip())
    except ValueError:
        return None


def _resolve_legislator_id(
    arkleg_member_id: str | None, legislators: list[dict]
) -> object | None:
    """Match a sponsor's arkleg member id to a platform legislator UUID.

    0 or >1 matches leaves the id null with the name intact — the name is the
    fact the sponsor row proves; the id is a convenience for the consumer.
    """
    if not arkleg_member_id:
        return None
    matches = [
        row
        for row in legislators
        if isinstance(row, dict) and (row.get("arkleg_member_id") or "") == arkleg_member_id
    ]
    if len(matches) != 1:
        return None
    return matches[0].get("id")


def derive_hearing_attribution(
    roster: list[dict],
    agenda_items: list[dict] | None,
    sponsors_by_bill: dict[str, list[dict]],
    legislators: list[dict],
    context: str = "?",
) -> HearingAttribution:
    """Pure derivation over already-fetched platform payloads.

    ``roster`` is the ``members`` list of the date-scoped committee roster.
    ``agenda_items`` are platform ``AgendaItemInfo`` dicts, or None when the
    agenda could not be established at all (which is not the same answer as an
    agenda that is genuinely empty). ``sponsors_by_bill`` maps a bill's platform
    UUID (string) to its sponsor rows; a bill missing from the map is one we
    could not read, which is the same answer as a bill with no sponsor: omit the
    presenter.

    Pure also means total: this is fed by an external API, so a hostile or
    half-migrated payload has to be skipped, never raised on.
    """
    chaired_by = None
    # co_chair / vice_chair are deliberately NOT promoted. A joint committee's
    # co-chairs are two people with equal claim, and a vice-chair is a different
    # office than the one we would be asserting.
    chair_row = _sole(roster if isinstance(roster, list) else [], "role", "chair", context)
    if chair_row is not None:
        chaired_by = _role_holder(chair_row, SOURCE_COMMITTEE_ROSTER, context)

    if agenda_items is None:
        return HearingAttribution(chaired_by=chaired_by, agenda=None)
    if not isinstance(agenda_items, list):
        logger.warning(
            "hearing attribution [%s]: agenda is %s, not a list — agenda unknown",
            context,
            type(agenda_items).__name__,
        )
        return HearingAttribution(chaired_by=chaired_by, agenda=None)

    agenda: list[HearingAgendaItemOut] = []
    for item in agenda_items:
        if not isinstance(item, dict):
            logger.warning(
                "hearing attribution [%s]: skipping non-dict agenda item %s",
                context,
                type(item).__name__,
            )
            continue
        bill = item.get("bill")
        if not isinstance(bill, dict):
            bill = {}
        bill_uuid = str(bill.get("id")) if bill.get("id") else None
        presented_by = None
        if bill_uuid:
            sponsor_row = _sole(
                sponsors_by_bill.get(bill_uuid) or [],
                "sponsor_type",
                "primary",
                f"{context} bill={bill_uuid}",
            )
            if sponsor_row is not None:
                presented_by = _role_holder(
                    sponsor_row,
                    SOURCE_BILL_SPONSOR,
                    f"{context} bill={bill_uuid}",
                    # Explicit, so an ambiguous resolution stays null instead of
                    # falling back to an id the sponsor row should not be trusted for.
                    legislator_id=_resolve_legislator_id(
                        _opt_text(sponsor_row, "arkleg_member_id"), legislators
                    ),
                )
        # A missing order is not order 0 — 0 is a legitimate position platform
        # can send — so it stays null rather than being coerced into a number
        # platform never stated. bool is an int subclass and is not an order.
        raw_order = item.get("item_order")
        has_order = isinstance(raw_order, int) and not isinstance(raw_order, bool)
        item_order = raw_order if has_order else None
        agenda.append(
            HearingAgendaItemOut(
                item_order=item_order,
                bill_id=_opt_text(bill, "bill_id"),
                bill_title=_opt_text(bill, "title"),
                bill_subtitle=_opt_text(item, "bill_subtitle"),
                presented_by=presented_by,
            )
        )
    # The field promises agenda order, so sort here rather than inherit whatever
    # order the platform query happened to return. Items platform gave no order
    # for cannot jump ahead of ones it did: they keep their arrival order, after
    # the ordered ones. `sort` is stable, so enumerate() is enough to hold it.
    agenda = [
        item
        for _, item in sorted(
            enumerate(agenda),
            key=lambda pair: (
                pair[1].item_order is None,
                pair[1].item_order if pair[1].item_order is not None else pair[0],
            ),
        )
    ]
    return HearingAttribution(chaired_by=chaired_by, agenda=agenda)


async def _read_roster(hearing, context: str) -> list[dict]:
    """The chair half of the I/O, isolated so a broken agenda cannot discard an
    already-resolved chair. They are independent facts from independent
    endpoints and must fail independently."""
    from . import platform as platform_api

    # A chair without an as-of date would be "whichever roster we ingested
    # last", which is the exact fabrication the date scoping exists to stop.
    # No date or no committee code means no roster call at all.
    if not (hearing.committee_id_ext and hearing.date):
        return []
    try:
        rows = await platform_api.get_committee_members(
            hearing.committee_id_ext,
            as_of=hearing.date.isoformat(),
            jurisdiction=hearing.jurisdiction,
        )
    except Exception as exc:
        logger.warning("hearing attribution [%s]: roster read failed: %s", context, exc)
        return []
    return rows if isinstance(rows, list) else []


async def _read_agenda_items(hearing, context: str) -> list[dict] | None:
    """The agenda half of the I/O. Returns None for "could not establish" and a
    list only when platform actually answered, so an outage never gets to assert
    that a meeting had no bills."""
    from . import platform as platform_api

    if not hearing.platform_scheduled_meeting_id:
        return None
    try:
        detail = await platform_api.get_hearing_detail(
            str(hearing.platform_scheduled_meeting_id)
        )
    except Exception as exc:
        logger.warning("hearing attribution [%s]: hearing detail read failed: %s", context, exc)
        return None
    if not isinstance(detail, dict):
        return None
    items = detail.get("agenda")
    if items is None:
        return None
    if not isinstance(items, list):
        logger.warning(
            "hearing attribution [%s]: agenda payload is %s, not a list",
            context,
            type(items).__name__,
        )
        return None
    return items


async def _read_sponsors(bill_uuids: list[str], context: str) -> dict[str, list[dict]]:
    """Sponsor rows for the agenda's bills, one read per DISTINCT bill.

    Platform joins agenda items by (committee, calendar date), so one bill can
    appear on several items; issuing a read per occurrence both wastes calls and
    defeats the TTL cache, since concurrent duplicates all miss together.
    """
    from . import platform as platform_api

    out: dict[str, list[dict]] = {}
    if not bill_uuids:
        return out
    semaphore = asyncio.Semaphore(_BILL_FETCH_CONCURRENCY)

    async def _one(bill_uuid: str):
        async with semaphore:
            return await platform_api.get_bill(bill_uuid)

    # Concurrent over the TTL cache: a repeated read of a busy agenda costs
    # nothing, and one bad bill cannot sink the rest of the items.
    results = await asyncio.gather(
        *(_one(b) for b in bill_uuids), return_exceptions=True
    )
    for bill_uuid, res in zip(bill_uuids, results, strict=True):
        if isinstance(res, BaseException):
            logger.warning(
                "hearing attribution [%s]: bill %r read failed: %s", context, bill_uuid, res
            )
            continue
        if isinstance(res, dict):
            sponsors = res.get("sponsors")
            out[bill_uuid] = sponsors if isinstance(sponsors, list) else []
    return out


async def load_hearing_attribution(hearing) -> HearingAttribution:
    """Gather the platform reads for one hearing and derive its attribution.

    Never raises and never 500s the transcript it decorates: every failure mode
    (platform unreachable, non-200, timeout, malformed payload, unlinked
    hearing, missing committee code, missing date) collapses to the same empty
    answer, logged as a warning. The transcript is the product; these fields are
    additive, and additive work does not get to slow the read it decorates.
    """
    from . import platform as platform_api

    context = str(getattr(hearing, "id", "?"))
    # Held outside the deadline's scope on purpose. A stage that already
    # answered is a fact we have; the deadline expiring in a LATER stage must
    # not throw it away, or the two facts stop failing independently at exactly
    # the moment the platform is slow.
    roster: list[dict] = []
    agenda_items: list[dict] | None = None
    sponsors_by_bill: dict[str, list[dict]] = {}
    legislators: list[dict] = []
    try:
        async with asyncio.timeout(_OVERALL_TIMEOUT_SECONDS):
            # Independent endpoints, so pay for them once, not one after another.
            roster, agenda_items = await asyncio.gather(
                _read_roster(hearing, context),
                _read_agenda_items(hearing, context),
            )

            # De-duplicated, order preserved: the same bill on two agenda items
            # is one fact and one read.
            bill_uuids = list(
                dict.fromkeys(
                    str(item["bill"]["id"])
                    for item in (agenda_items or [])
                    if isinstance(item, dict)
                    and isinstance(item.get("bill"), dict)
                    and item["bill"].get("id")
                )
            )
            sponsors_by_bill = await _read_sponsors(bill_uuids, context)

            # Only needed to turn a sponsor's arkleg id into a platform UUID.
            # Its own failure costs ids, never names, and never the chair.
            if sponsors_by_bill:
                try:
                    legislators = await platform_api.get_legislators(hearing.jurisdiction)
                except Exception as exc:
                    logger.warning(
                        "hearing attribution [%s]: legislator read failed; "
                        "sponsor ids stay null: %s",
                        context,
                        exc,
                    )
    # Broad by design, and it covers the deadline above: this is a decoration on
    # a read that must still serve, so a failed stage contributes its empty
    # value and the stages that did answer are still derived below.
    except Exception as exc:
        logger.warning("hearing attribution incomplete for %s: %s", context, exc)

    try:
        return derive_hearing_attribution(
            roster, agenda_items, sponsors_by_bill, legislators, context
        )
    # The derivation is written to be total; this is the guarantee that a bug in
    # it degrades the two added fields rather than 500-ing the transcript.
    except Exception as exc:
        logger.warning("hearing attribution derivation failed for %s: %s", context, exc)
        return HearingAttribution()
