"""Hearings may be 'provisional': live capture text published before the archive lands.

Widens hearings_ingest_status_check by one value (live_provisional.py). No rows change.

Revision ID: 0030_provisional_status
Revises: 0029_proposal_prints
Create Date: 2026-11-17
"""
from __future__ import annotations

from alembic import op

revision: str = "0030_provisional_status"
down_revision: str | None = "0029_proposal_prints"
branch_labels = None
depends_on = None

BEFORE = ("pending", "downloading", "downloaded", "transcribing", "matched", "reviewed", "failed")
AFTER = (*BEFORE, "provisional")


def _check(values: tuple[str, ...]) -> None:
    op.drop_constraint("hearings_ingest_status_check", "hearings", type_="check")
    op.create_check_constraint(
        "hearings_ingest_status_check", "hearings",
        "ingest_status IN (" + ", ".join(f"'{v}'" for v in values) + ")",
    )


def upgrade() -> None:
    _check(AFTER)


def downgrade() -> None:
    # Refuses while any provisional row exists; delete or adopt those first.
    _check(BEFORE)
