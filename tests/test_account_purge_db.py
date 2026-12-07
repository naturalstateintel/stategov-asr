"""D24: deleting an account deletes its pending proposals; verdicts stay, anonymous.

SKIPPED unless MEDIA_TEST_DATABASE_URL is set (needs real Postgres). See test_swipe_db.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from .test_swipe_db import DB_URL, TAL, _seed, factory  # noqa: F401 - factory is a fixture

pytestmark = pytest.mark.skipif(
    not DB_URL, reason="MEDIA_TEST_DATABASE_URL not set — DB integration test skipped"
)

PRIMARY = "https://clerk.example"
OTHER_ISSUER = "https://other.example"


@pytest.fixture
def primary(monkeypatch):
    from legtrack_media import account_purge
    from legtrack_media.api import internal

    monkeypatch.setattr(account_purge, "allowed_issuers", lambda: [PRIMARY])
    monkeypatch.setattr(internal, "allowed_issuers", lambda: [PRIMARY])
    monkeypatch.setattr(account_purge, "get_settings",
                        lambda: SimpleNamespace(clerk_secret_key="sk_test", clerk_api_url="https://api.clerk.test"))
    monkeypatch.setattr(account_purge, "_last_sweep", None)


async def _propose(s, who, hid, idx, name, issuer=PRIMARY):
    from legtrack_media import swipe

    return await swipe.create_proposal(s, proposer=who, proposer_issuer=issuer, proposer_org="org_aaaaaaaaaa",
                                       hearing_id=hid, segment=idx, scope="segment", name=name,
                                       legislator_id=None)


async def test_purge_deletes_pending_keeps_verdicts_anonymous(factory, primary):  # noqa: F811
    from sqlalchemy import select

    from legtrack_media import account_purge, swipe
    from legtrack_media.models import ReviewCard, SpeakerProposal

    hid, _ = await _seed(factory)
    async with factory() as s:
        alone = await _propose(s, "user_gone", hid, 0, "Bob Stone")
        shared = await _propose(s, "user_gone", hid, 3, "Ann Lee")
        await _propose(s, "user_stays", hid, 3, "Ann Lee")
        decided = await _propose(s, "user_gone", hid, 4, "Cal Ray")
        elsewhere = await _propose(s, "user_gone", hid, 1, "Dee Fox", issuer=OTHER_ISSUER)
        await s.commit()
        await swipe.apply_verdict(s, decided.card_id, "reject", TAL)
        await s.commit()
        ids = {"alone": alone.card_id, "shared": shared.card_id, "decided": decided.card_id}

        out = await account_purge.purge_account(s, "user_gone", PRIMARY)
        await s.commit()
        assert out == {"deleted": 2, "cards_withdrawn": 1, "anonymized": 1}
        cards = {c.id: c.status for c in (await s.execute(select(ReviewCard))).scalars()}
        assert cards[ids["alone"]] == "withdrawn"
        assert cards[ids["shared"]] == "pending"  # someone else still asks for it
        assert cards[ids["decided"]] == "rejected"  # the staff verdict stays
        rows = {p.id: p for p in (await s.execute(select(SpeakerProposal))).scalars()}
        assert alone.id not in rows and shared.id not in rows
        kept = rows[decided.id]
        assert kept.status == "rejected" and kept.proposer.startswith("deleted:")
        assert kept.proposer_org is None and kept.proposer_issuer is None
        # The same user id under another Clerk instance is someone else.
        assert rows[elsewhere.id].proposer == "user_gone"


async def test_sweep_purges_only_what_clerk_no_longer_has(factory, primary, monkeypatch):  # noqa: F811
    from sqlalchemy import select

    from legtrack_media import account_purge
    from legtrack_media.models import SpeakerProposal

    hid, _ = await _seed(factory)
    async with factory() as s:
        for i in range(6):
            await _propose(s, f"user_{i}", hid, i % 5, f"Name {i}")
        await _propose(s, "user_x", hid, 1, "Name X", issuer=OTHER_ISSUER)
        await s.commit()

    asked: list[str] = []

    async def clerk(gone, answer=False):
        async def has(_client, uid):
            asked.append(uid)
            return answer if uid in gone else True
        monkeypatch.setattr(account_purge, "_clerk_has_user", has)

    async with factory() as s:
        await clerk({"user_0", "user_1", "user_2"})  # 3 of 6 missing: wrong instance, purge none
        assert (await account_purge.sweep_deleted_proposers(s))["refused"] == 3
        assert "user_x" not in asked  # another issuer's accounts are never looked up
        await clerk({"user_0"}, answer=None)  # Clerk gives no answer: stop
        assert (await account_purge.sweep_deleted_proposers(s, force=True))["purged"] == 0
        await clerk({"user_0"})
        assert (await account_purge.sweep_deleted_proposers(s, force=True)) == {"checked": 6, "purged": 1}
        assert (await account_purge.sweep_deleted_proposers(s))["skipped"] == 1  # once a day
        await s.commit()
        left = set((await s.execute(select(SpeakerProposal.proposer))).scalars())
        assert "user_0" not in left and {"user_1", "user_5", "user_x"} <= left


async def test_internal_purge_route(factory, primary):  # noqa: F811
    from httpx import ASGITransport, AsyncClient

    from legtrack_media.auth import require_internal_token
    from legtrack_media.db import get_session
    from legtrack_media.main import app

    hid, _ = await _seed(factory)
    async with factory() as s:
        await _propose(s, "user_gone", hid, 0, "Bob Stone")
        await s.commit()

    async def session():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_session] = session
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            assert (await c.post("/internal/accounts/user_gone/purge")).status_code in (401, 403, 503)
            app.dependency_overrides[require_internal_token] = lambda: None
            assert (await c.post("/internal/accounts/not-a-user/purge")).status_code == 422
            r = await c.post("/internal/accounts/user_gone/purge")
            assert r.status_code == 200 and r.json() == {"deleted": 1, "cards_withdrawn": 1, "anonymized": 0}
    finally:
        app.dependency_overrides.clear()
