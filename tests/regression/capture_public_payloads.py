"""Revision-agnostic seed + capture harness for the epic-1 transcript guard.

Story 1.4 has to prove that stripping speaker identity (stories 1.2 / 1.3) cost
the transcript surface nothing. The only honest way to prove that is to capture
what the API ACTUALLY served before the epic and compare. So this file is
deliberately written to run unchanged at BOTH the pre-epic revision `c5cf164`
and at HEAD: it imports only `legtrack_media.models`, `.db`, `.main` and
`.platform`, all of which exist at both, and never mentions
`hearing_attribution`, `AdminTranscriptSegmentOut` or anything else epic 1 added.

`models.py`, `alembic/`, `dedup.py`, `speakers/` and `pyproject.toml` are
byte-identical at `c5cf164` and HEAD, which is why one seed can run on both
sides and the only variable left is the serving code the epic actually changed.

REGENERATING THE BASELINE ARTIFACT
----------------------------------
`baseline-c5cf164.json` is a REAL capture, never hand-written. To reproduce it::

    # 1. scratch Postgres, on its own database name so it cannot be
    #    contaminated by (or contaminate) a HEAD test run
    docker run -d -p 5466:5432 -e POSTGRES_PASSWORD=postgres \
        -e POSTGRES_DB=legtrack_media_test postgres:16
    psql "postgres://postgres:postgres@localhost:5466/postgres" \
        -c 'CREATE DATABASE legtrack_media_baseline'

    # 2. check the pre-epic revision out beside the repo and build its env
    git worktree add /tmp/baseline-c5cf164 c5cf164
    cd /tmp/baseline-c5cf164/modules/media && uv sync

    # 3. copy THIS harness in (it is not present at that revision) and run it
    mkdir -p tests/regression && cp <repo>/modules/media/tests/regression/\
capture_public_payloads.py tests/regression/
    # CAPTURE_SOURCE_REVISION is REQUIRED — `main()` exits 2 without it, because
    # an artifact that does not name the revision it was really taken at is
    # indistinguishable from one regenerated at HEAD.
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5466/legtrack_media_baseline \
        CAPTURE_SOURCE_REVISION=c5cf164 \
        uv run python tests/regression/capture_public_payloads.py \
        <repo>/modules/media/tests/regression/baseline-c5cf164.json

    # 4. clean up — the worktree and the scratch database are both temporary
    git worktree remove --force /tmp/baseline-c5cf164
    psql "postgres://postgres:postgres@localhost:5466/postgres" \
        -c 'DROP DATABASE legtrack_media_baseline'

DETERMINISM
-----------
Every seeded row uses a FIXED UUID and a FIXED date, and every platform HTTP
call is stubbed out (`offline_platform`) so no network is touched and nothing
wall-clock-dependent reaches the payload. Two runs of this harness at the same
revision must be byte-identical, or the comparison it feeds is worthless.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import date
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:  # pragma: no cover - typing only
    # Both names exist at `c5cf164` and at HEAD; kept behind TYPE_CHECKING so
    # the harness imports nothing at runtime that it does not actually use.
    from httpx import AsyncClient
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

PUBLIC = "/api/modules/media"

# --- fixed identities -------------------------------------------------------
# Nothing here may be a `uuid4()` default: a served id that changes per run
# would force the comparison to be loosened, and a loosened comparison is how a
# regression guard quietly stops guarding.
HEARING_A_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
HEARING_B_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
HEARING_C_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
EXTERNAL_SPEAKER_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
LEGISLATOR_ID = uuid.UUID("77777777-7777-7777-7777-777777777777")

HEARING_A_DATE = date(2026, 3, 30)
HEARING_B_DATE = date(2026, 2, 10)
# Hearing C has NO date on purpose. `date DESC NULLS LAST` is only observable
# if something in the corpus actually sorts as NULL: with two dated hearings,
# deleting `.nullslast()` from `public.py` would leave this guard green.
HEARING_C_DATE = None

# --- the hostile text set ---------------------------------------------------
# Each string is carrying at least one thing that a serializer, an ORM, a JSON
# round-trip or a naive "sanitiser" could plausibly mangle. If any of these come
# back altered, "text stays verbatim" is false.
#
#   A0  leading + trailing whitespace, em dash, the attributed legislator's OWN
#       NAME inside the words (story 1.3 removed the FIELD, it never scrubbed
#       the speech), and the shared search term.
#   A1  curly quotes, a LIKE `_` metacharacter, an embedded newline.
#   A2  non-ASCII (naïve, café) and a LIKE `%` metacharacter.
#   A3  non-Latin scripts.
#   B0  the shared search term on an EARLIER hearing, so search ordering by
#       `date DESC` is observable rather than vacuous.
#   B1  decoys that a LIKE metacharacter would wildcard onto ("1000" for `%`,
#       "lineXitem" for `_`).
#   C0  the shared search term on a hearing with a NULL date, so `NULLS LAST`
#       has something to place and the ordering assertion is not vacuous.
SEG_A0 = "  Senator Clarke Tucker moved that the budget—the amended one—be adopted.  "
SEG_A1 = "He read “the budget line_item” aloud.\nThen the room went quiet."
SEG_A2 = "Revenues rose 100% over naïve estimates for the café renovation."
SEG_A3 = "Ελληνικά and 日本語 appear verbatim in the record."
SEG_B0 = "The budget hearing continues at 9 a.m."
SEG_B1 = "We logged 1000 requests and one lineXitem note."
SEG_C0 = "An undated budget briefing was entered into the record."

SEG_A0_WORDS = [
    {"text": "Senator", "start_ms": 0, "end_ms": 400, "confidence": 0.99},
    {"text": "Clarke", "start_ms": 400, "end_ms": 800, "confidence": 0.97},
]

# The four searches captured. `budget` and `BUDGET` are the case-insensitivity
# pair; the last two are the LIKE-metacharacter pair.
SEARCH_QUERIES: dict[str, str] = {
    "search_budget": "budget",
    "search_budget_upper": "BUDGET",
    "search_percent": "100%",
    "search_underscore": "line_item",
}

CAPTURE_KEYS = ("transcript_raw", "transcript_turns", *SEARCH_QUERIES)


# Module-level caches in `legtrack_media.platform` that exist at BOTH `c5cf164`
# and HEAD, checked BY NAME. The discovery pass below is what makes the harness
# revision-agnostic (HEAD added `_hearing_detail_cache` and `_bill_cache`), but
# discovery alone only proves it matched SOMETHING: with four caches at HEAD, a
# rename or a re-typing of any one of them left the other three matching and the
# count-based assert green. These two are the floor.
REQUIRED_PLATFORM_CACHES = ("_legislators_cache", "_committee_members_cache")


def _clear_platform_caches(platform: object) -> list[str]:
    """Empty every module-level TTL cache in `legtrack_media.platform`, and
    return the names of the ones cleared.

    Patching the `httpx` seam is not enough on its own: the module holds ~300s
    in-process caches IN FRONT of it, and nothing else in the suite clears them.
    A capture running after another test module has warmed a cache would read
    the warm value and never reach the stub, which makes the capture
    order-dependent.

    Scope note, because an earlier version of this docstring overstated it: the
    seed leaves `platform_scheduled_meeting_id` and `committee_id_ext` NULL, so
    at HEAD `load_hearing_attribution` short-circuits before it consults any
    cache, and no warm cache can currently reach a HEAD payload. Where it really
    bites is the `c5cf164` side, whose per-segment `legislator_name` hydration
    does read `_legislators_cache` — and it would bite HEAD the moment a future
    seed populated that linkage. It is cheap correctness, not a live bug fix.

    Discovered by introspection rather than by name because the harness must
    also run at `c5cf164`, where the set of caches is different (`get_bill` and
    `get_hearing_detail` are epic-1 additions). Anything shaped like a
    `dict[str, tuple[float, V]]` module global named `_*_cache` is one.
    """
    cleared = []
    for name in [n for n in dir(platform) if n.startswith("_") and n.endswith("_cache")]:
        cache = getattr(platform, name, None)
        if isinstance(cache, dict):
            cache.clear()
            cleared.append(name)
    return cleared


_NETWORK_CAPABLE_HTTPX_NAMES = frozenset(
    {
        # Anything on the `httpx` module that can open a connection by itself.
        # `AsyncClient` is stubbed below; the rest are refused outright, because
        # delegating them to the real module (as this stub used to) left the
        # "offline" guarantee true only for the one door we happened to expect.
        "Client",
        "AsyncHTTPTransport",
        "HTTPTransport",
        "request",
        "stream",
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "head",
        "options",
    }
)


@contextmanager
def offline_platform() -> Iterator[list[str]]:
    """Make `legtrack_media.platform` incapable of reaching the network.

    Patched at the `httpx` seam rather than per function, because the two
    revisions expose DIFFERENT function sets: HEAD added `get_hearing_detail`
    and `get_bill` for story 1.2's hearing-level attribution, and neither name
    exists at `c5cf164`. `platform.httpx` exists at both, so one patch covers
    every call site at every revision, present and future.

    Every stubbed call answers 503, which is a path all of these helpers already
    handle by degrading to nothing. At `c5cf164` that means an unresolved
    `legislator_name`; at HEAD it means `chaired_by` and `agenda` come back
    unresolved. Both are the intended state: the capture is about transcript
    text, not about attribution content.

    YIELDS the list of intercepted uses of the `httpx` seam, so "this capture
    touched no platform HTTP at all" is an assertable fact rather than a claim
    in a docstring. Every stubbed verb and every refused network-capable name
    appends to it. Because `load_hearing_attribution` catches `Exception`
    broadly and degrades to an empty attribution, a refusal raised inside it
    would otherwise be indistinguishable from the intended offline result — the
    record is what survives that swallow.
    """
    import legtrack_media.platform as platform

    real_httpx = platform.httpx
    attempts: list[str] = []

    class _OfflineResponse:
        """A 503 with an empty body, as httpx would really present one.

        `json()` raises what `httpx.Response.json()` raises on an empty body —
        a `json.JSONDecodeError` — rather than a bare `ValueError`, so a caller
        that distinguishes the two behaves the same offline as it would against
        a real unavailable platform.
        """

        status_code = 503
        text = ""
        content = b""
        headers: ClassVar[dict[str, str]] = {}

        def json(self, **kwargs: object) -> object:
            return json.loads(self.content)

        def raise_for_status(self) -> _OfflineResponse:
            raise real_httpx.HTTPStatusError(
                "offline capture: platform is unavailable",
                request=real_httpx.Request("GET", "http://offline.invalid"),
                response=real_httpx.Response(503),
            )

        def __getattr__(self, name: str) -> object:
            # Same reasoning as `_OfflineClient.__getattr__`: an unmodelled
            # response attribute would raise `AttributeError`, which
            # `load_hearing_attribution` swallows into the empty attribution the
            # tests assert — a broken stub reading as a pass. Recorded first, so
            # the `offline == []` assertion goes red even after the swallow.
            attempts.append(f"Response.{name}")
            raise RuntimeError(
                f"offline capture: httpx.Response.{name} is not modelled by the "
                "offline stub. Add it rather than letting the caller degrade."
            )

    class _OfflineClient:
        """Every verb answers 503. No verb reaches the network, ever.

        The verb list is exhaustive rather than minimal on purpose: an
        `AttributeError` from a missing verb would be swallowed by
        `load_hearing_attribution`'s broad `except Exception` and degrade into
        an EMPTY attribution — which is exactly what the offline test asserts,
        so a broken stub would look like a passing test.
        """

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _OfflineClient:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def aclose(self) -> None:
            return None

        async def request(self, *args: object, **kwargs: object) -> _OfflineResponse:
            attempts.append("AsyncClient.request")
            return _OfflineResponse()

        async def get(self, *args: object, **kwargs: object) -> _OfflineResponse:
            attempts.append("AsyncClient.get")
            return _OfflineResponse()

        async def post(self, *args: object, **kwargs: object) -> _OfflineResponse:
            attempts.append("AsyncClient.post")
            return _OfflineResponse()

        async def put(self, *args: object, **kwargs: object) -> _OfflineResponse:
            attempts.append("AsyncClient.put")
            return _OfflineResponse()

        async def patch(self, *args: object, **kwargs: object) -> _OfflineResponse:
            attempts.append("AsyncClient.patch")
            return _OfflineResponse()

        async def delete(self, *args: object, **kwargs: object) -> _OfflineResponse:
            attempts.append("AsyncClient.delete")
            return _OfflineResponse()

        # ASYNC context manager: real `httpx.AsyncClient.stream` is used as
        # `async with client.stream(...)`. A plain `@contextmanager` here raises
        # `TypeError` at the `async with`, which `load_hearing_attribution`
        # swallows into an empty attribution — the stub would be broken and the
        # tests would still pass, the exact failure this class exists to avoid.
        @asynccontextmanager
        async def stream(self, *args: object, **kwargs: object):
            attempts.append("AsyncClient.stream")
            yield _OfflineResponse()

        def __getattr__(self, name: str) -> object:
            # The verb list above is meant to be exhaustive, but `send`, `head`,
            # `options` and `build_request` are all real `httpx.AsyncClient`
            # entry points it does not model. Falling through to `AttributeError`
            # would be swallowed by `load_hearing_attribution` and degrade into
            # the empty attribution the tests assert. Recorded before raising so
            # `offline == []` still catches it after the swallow.
            attempts.append(f"AsyncClient.{name}")
            raise RuntimeError(
                f"offline capture: httpx.AsyncClient.{name} is not stubbed. Add "
                "it to the offline client rather than letting the caller "
                "silently degrade to an empty result."
            )

    class _OfflineHttpx:
        """Stands in for the `httpx` MODULE.

        `AsyncClient` is replaced with the offline one. Every OTHER name that
        can open a connection on its own — `Client`, the module-level verbs,
        the transports — is refused, because delegating them to the real module
        (as this stub first did) made the offline guarantee true only for the
        one door we happened to think of: `httpx.get(...)` or a sync
        `httpx.Client` in a future `platform.py` helper would have gone
        straight to production mid-capture.

        Everything genuinely inert (exception classes, `Timeout`, `Limits`,
        `Request`, `Response`, `URL`) still delegates, so an unstubbed lookup
        raises nothing and a call site cannot silently fail into a pass.
        """

        AsyncClient = _OfflineClient

        def __getattr__(self, name: str) -> object:
            if name in _NETWORK_CAPABLE_HTTPX_NAMES:
                attempts.append(f"httpx.{name}")
                raise RuntimeError(
                    f"offline capture: httpx.{name} can open a connection and is "
                    "refused. Route platform I/O through httpx.AsyncClient, which "
                    "this harness stubs, or extend the stub."
                )
            return getattr(real_httpx, name)

    cleared = _clear_platform_caches(platform)
    missing = [n for n in REQUIRED_PLATFORM_CACHES if n not in cleared]
    assert not missing, (
        f"legtrack_media.platform caches {missing} were not cleared (cleared: "
        f"{cleared}) — a warm cache could bypass the stub for exactly those "
        "reads. They were probably renamed or re-typed as something other than "
        "a plain dict; update REQUIRED_PLATFORM_CACHES / _clear_platform_caches."
    )
    platform.httpx = _OfflineHttpx()  # type: ignore[assignment]
    try:
        yield attempts
    finally:
        platform.httpx = real_httpx
        # Also on the way OUT: nothing this block cached (all 503 degradations)
        # should be visible to a later test that expects to reach a stub of its
        # own, or to a real call.
        _clear_platform_caches(platform)


async def seed(factory: async_sessionmaker[AsyncSession]) -> None:
    """Insert the three known hearings. NOT idempotent: call once per schema.

    Every row carries a FIXED primary key, so a second call against the same
    schema raises a unique-violation on `Hearing.id` rather than re-seeding.
    Fixed keys are the point (a `uuid4()` default would make the capture drift
    per run); the cost is that the caller owns creating a clean schema first.

    Three hearings, not one: with a single hearing the search ordering
    assertion (`date DESC NULLS LAST, idx ASC`) has nothing to order against
    and would pass vacuously. Two dated hearings make `date DESC` observable;
    the third, with a NULL date, is what makes `NULLS LAST` observable — with
    only the dated pair, deleting `.nullslast()` from `public.py` would not
    move a single hit.

    `post_processing_flags` is left empty on purpose so `trim_to_content` is a
    no-op and every seeded segment reaches the payload — the dedup trim is the
    only read-path filter and this guard is not the place to exercise it.
    `platform_scheduled_meeting_id` is left NULL so HEAD's hearing-level
    attribution has nothing to resolve, which is what keeps the two captures
    comparable.
    """
    from legtrack_media.models import ExternalSpeaker, Hearing, TranscriptSegment

    # The search `order_by` has no tiebreak past `(date, idx)`, so two hearings
    # sharing a date would leave their hits in whatever order Postgres felt
    # like and reruns would stop being byte-identical.
    assert HEARING_A_DATE != HEARING_B_DATE, "seeded dates must differ or search order is unstable"
    assert HEARING_C_DATE is None, "hearing C must stay undated — it is the NULLS LAST case"

    async with factory() as s:
        s.add(
            ExternalSpeaker(
                id=EXTERNAL_SPEAKER_ID,
                display_name="Steve Unger",
                display_name_normalized="steve unger",
                kind="witness",
            )
        )
        s.add(
            Hearing(
                id=HEARING_A_ID,
                arkleg_hearing_id="regression-hearing-a",
                title="Senate Revenue & Tax",
                ingest_status="matched",
                jurisdiction="AR",
                date=HEARING_A_DATE,
                video_url="https://cdn.example/a.mp4",
                duration_ms=3_600_000,
            )
        )
        s.add(
            Hearing(
                id=HEARING_B_ID,
                arkleg_hearing_id="regression-hearing-b",
                title="House Education",
                ingest_status="matched",
                jurisdiction="AR",
                date=HEARING_B_DATE,
                video_url="https://cdn.example/b.mp4",
                duration_ms=1_800_000,
            )
        )
        s.add(
            Hearing(
                id=HEARING_C_ID,
                arkleg_hearing_id="regression-hearing-c",
                title="Joint Budget (undated)",
                ingest_status="matched",
                jurisdiction="AR",
                date=HEARING_C_DATE,
                video_url="https://cdn.example/c.mp4",
                duration_ms=900_000,
            )
        )
        await s.flush()
        s.add_all(
            [
                # A0 + A1 share every grouping key, so they must collapse into
                # ONE turn — that is what makes the turn-text join testable.
                TranscriptSegment(
                    hearing_id=HEARING_A_ID,
                    idx=0,
                    start_ms=0,
                    end_ms=4_000,
                    text=SEG_A0,
                    diarization_label="A",
                    legislator_id=LEGISLATOR_ID,
                    confidence=0.91,
                    source_method="voice_match",
                    # Deep-copied: SQLAlchemy keeps the identical object on the
                    # instance as the JSONB value, so handing the module
                    # constant straight in would let any in-place mutation
                    # downstream rewrite the very list the timestamp assertions
                    # compare against.
                    words=copy.deepcopy(SEG_A0_WORDS),
                ),
                TranscriptSegment(
                    hearing_id=HEARING_A_ID,
                    idx=1,
                    start_ms=4_000,
                    end_ms=8_000,
                    text=SEG_A1,
                    diarization_label="A",
                    legislator_id=LEGISLATOR_ID,
                    confidence=0.87,
                    source_method="voice_match",
                ),
                # A2 + A3 are the external speaker's turn.
                TranscriptSegment(
                    hearing_id=HEARING_A_ID,
                    idx=2,
                    start_ms=8_000,
                    end_ms=12_000,
                    text=SEG_A2,
                    diarization_label="B",
                    external_speaker_id=EXTERNAL_SPEAKER_ID,
                    confidence=0.88,
                    source_method="manual",
                ),
                TranscriptSegment(
                    hearing_id=HEARING_A_ID,
                    idx=3,
                    start_ms=12_000,
                    end_ms=16_000,
                    text=SEG_A3,
                    diarization_label="B",
                    external_speaker_id=EXTERNAL_SPEAKER_ID,
                    confidence=0.88,
                    source_method="manual",
                ),
                TranscriptSegment(
                    hearing_id=HEARING_B_ID,
                    idx=0,
                    start_ms=0,
                    end_ms=3_000,
                    text=SEG_B0,
                    diarization_label="A",
                    source_method="unknown",
                ),
                TranscriptSegment(
                    hearing_id=HEARING_B_ID,
                    idx=1,
                    start_ms=3_000,
                    end_ms=6_000,
                    text=SEG_B1,
                    diarization_label="A",
                    source_method="unknown",
                ),
                # The NULL-date hearing's single hit. It carries the shared
                # `budget` term so it lands in the same result set as A and B
                # and its POSITION (last, under NULLS LAST) is captured.
                TranscriptSegment(
                    hearing_id=HEARING_C_ID,
                    idx=0,
                    start_ms=0,
                    end_ms=2_000,
                    text=SEG_C0,
                    diarization_label="A",
                    source_method="unknown",
                ),
            ]
        )
        await s.commit()


async def capture(client: AsyncClient) -> dict:
    """Fetch every payload under guard and return it JSON-ready.

    Ordered so a diff of two captures reads top-to-bottom in the same order the
    story's acceptance criteria are written.

    The status checks raise explicitly rather than `assert`, because this
    function's output gets COMMITTED as evidence: under `python -O` a bare
    assert is compiled away, and a 404 or a 500 body would be written out as a
    "REAL capture" carrying a proud `source_revision`.
    """
    out: dict[str, object] = {}

    def _ok(resp, what: str):
        if resp.status_code != 200:
            raise RuntimeError(f"capture: {what} returned {resp.status_code}: {resp.text}")
        return resp.json()

    raw = await client.get(f"{PUBLIC}/hearings/{HEARING_A_ID}/transcript")
    out["transcript_raw"] = _ok(raw, "transcript_raw")

    turns = await client.get(
        f"{PUBLIC}/hearings/{HEARING_A_ID}/transcript", params={"shape": "turns"}
    )
    out["transcript_turns"] = _ok(turns, "transcript_turns")

    for key, q in SEARCH_QUERIES.items():
        r = await client.get(f"{PUBLIC}/transcripts/search", params={"q": q})
        out[key] = _ok(r, key)

    return out


async def _run(db_url: str) -> dict:
    """Stand the app up against `db_url`, seed, capture, tear the schema down."""
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    import legtrack_media.models  # noqa: F401 — register tables on Base.metadata
    from legtrack_media.db import Base, get_session
    from legtrack_media.main import app

    engine = create_async_engine(db_url, future=True)
    async with engine.begin() as conn:
        # DROP first, same reason the DB test module does: the seed uses fixed
        # primary keys, so a previous regeneration killed before its teardown
        # would make the next one die inside `seed()` with an opaque
        # UniqueViolation instead of just working. This is the procedure every
        # failure message points people at; it has to survive a rough exit.
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _override_session
    try:
        with offline_platform():
            await seed(factory)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://t") as c:
                payloads = await capture(c)
    finally:
        app.dependency_overrides.clear()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()
    return payloads


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <output.json>", file=sys.stderr)
        return 2
    db_url = os.environ.get("MEDIA_TEST_DATABASE_URL")
    if not db_url:
        print("MEDIA_TEST_DATABASE_URL is required", file=sys.stderr)
        return 2

    revision = os.environ.get("CAPTURE_SOURCE_REVISION", "")
    if not revision:
        print(
            "CAPTURE_SOURCE_REVISION is required — the artifact must name the "
            "revision it was really captured at",
            file=sys.stderr,
        )
        return 2

    # Checked BEFORE the capture, alongside the other two input errors, so a
    # typo'd path fails in a second rather than after a full seed-and-capture
    # cycle that then dies on `open()`.
    # Writability, not just "the directory exists": a path that is itself a
    # directory, or a file owned by root from an earlier sudo run, would
    # otherwise survive the check and die on `open()` after the full cycle.
    out_dir = os.path.dirname(os.path.abspath(argv[1]))
    if not os.path.isdir(out_dir):
        print(f"output directory does not exist: {out_dir}", file=sys.stderr)
        return 2
    if os.path.isdir(argv[1]):
        print(f"output path is a directory: {argv[1]}", file=sys.stderr)
        return 2
    target = argv[1] if os.path.exists(argv[1]) else out_dir
    if not os.access(target, os.W_OK):
        print(f"output path is not writable: {argv[1]}", file=sys.stderr)
        return 2

    payloads = asyncio.run(_run(db_url))
    artifact = {
        "source_revision": revision,
        "captured_by": "modules/media/tests/regression/capture_public_payloads.py",
        "procedure": (
            "See the module docstring of capture_public_payloads.py. This file "
            "is a REAL capture from a checkout of the named revision, produced "
            "by running that harness against a scratch Postgres. Never "
            "hand-edit it: regenerate it, and only when a story has "
            "deliberately changed the public transcript shape."
        ),
        "payloads": payloads,
    }
    with open(argv[1], "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {argv[1]} ({revision})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
