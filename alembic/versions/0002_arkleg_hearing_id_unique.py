"""unique constraint on hearings.arkleg_hearing_id

Lets `POST /internal/hearings/ready` idempotency work via UPSERT on
the arkleg-side hearing identifier.

Revision ID: 0002_arkleg_id_unique
Revises: 0001_initial
Create Date: 2026-05-11

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_arkleg_id_unique"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Drop the non-unique index from 0001 so we can add a unique one
    # with the same target column without ambiguity.
    op.drop_index("hearings_arkleg_idx", table_name="hearings")
    op.create_unique_constraint(
        "hearings_arkleg_hearing_id_key",
        "hearings",
        ["arkleg_hearing_id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "hearings_arkleg_hearing_id_key", "hearings", type_="unique"
    )
    op.create_index(
        "hearings_arkleg_idx", "hearings", ["arkleg_hearing_id"]
    )
