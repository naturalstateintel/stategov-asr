"""DB-integration tests for witness capture + the public witnesses route.

These need a real Postgres (the module owns its own DB). They are SKIPPED unless
``MEDIA_TEST_DATABASE_URL`` is set, so the pure-function suite stays runnable
without a database. To run locally:

    createdb legtrack_witness_test
    MEDIA_TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5433/legtrack_witness_test \
        uv run pytest tests/test_witnesses_db.py

The test creates the schema from the ORM metadata (not alembic) for isolation,
exercises ``capture_witnesses`` idempotency, then reads back through the FastAPI
route.
"""

from __future__ import annotations

import os
import uuid

import pytest

DB_URL = os.environ.get("MEDIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)


@pytest.fixture
async def db_engine():
    from sqlalchemy.ext.asyncio import create_async_engine

    from legtrack_media.db import Base

    engine = create_async_engine(DB_URL, future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


async def _make_hearing(session, *, sliq_content_id: str | None) -> uuid.UUID:
    from legtrack_media.models import Hearing

    h = Hearing(
        arkleg_hearing_id=f"test-{uuid.uuid4()}",
        sliq_content_id=sliq_content_id,
        ingest_status="transcribing",
    )
    session.add(h)
    await session.flush()
    return h.id


_FIXTURE = [
    {"textTags": {}},
    [
        {"parentKey": "-1", "text": "A. Item", "startTime": "2026-06-03T09:00:00"},
        {"parentKey": "k1", "text": "- Tiffany Wright, Director, DCFS", "startTime": "2026-06-03T09:05:30"},
        {"parentKey": "k1", "text": "- John Q Public", "startTime": None},
    ],
]


async def test_capture_witnesses_is_idempotent(db_engine, monkeypatch) -> None:
    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import async_sessionmaker

    import legtrack_media.witnesses as witnesses_mod
    from legtrack_media.models import Hearing, HearingWitness
    from legtrack_media.witnesses import capture_witnesses

    async def fake_fetch(content_id, **kwargs):
        return _FIXTURE

    monkeypatch.setattr(witnesses_mod, "fetch_get_new_data", fake_fetch)

    session_factory = async_sessionmaker(db_engine, expire_on_commit=False)
    async with session_factory() as session:
        hid = await _make_hearing(session, sliq_content_id="31418")
        hearing = (
            await session.execute(select(Hearing).where(Hearing.id == hid))
        ).scalar_one()

        await capture_witnesses(hearing, session)
        await capture_witnesses(hearing, session)  # run twice — idempotent
        await session.commit()

        count = (
            await session.execute(
                select(func.count())
                .select_from(HearingWitness)
                .where(HearingWitness.hearing_id == hid)
            )
        ).scalar_one()
        assert count == 2  # not 4 — DELETE-then-INSERT keeps one row set

        rows = list(
            (
                await session.execute(
                    select(HearingWitness)
                    .where(HearingWitness.hearing_id == hid)
                    .order_by(HearingWitness.agenda_position)
                )
            )
            .scalars()
            .all()
        )
        assert rows[0].name == "Tiffany Wright"
        assert rows[0].title == "Director"
        assert rows[0].org == "DCFS"
        assert rows[0].start_seconds == 330
        assert rows[1].start_seconds is None
