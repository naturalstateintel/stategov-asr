"""Add sliq_content_id to hearings.

The Arkansas SLIQ PowerBrowserV2 numeric content id (e.g. "31418"), parsed at
ingest from the PowerBrowser watch URL. Gives the product app a deterministic key
to map a hearing to its live SLIQ feed (live status + agenda timeline / chapters);
arkleg's meeting id (committee_id_ext) is a different id space. New rows are
populated on ingest; existing rows via scripts/backfill_sliq_content_id.py.

Revision ID: 0008_sliq_content_id
Revises: 0007_mixed_source_method
Create Date: 2026-06-03

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_sliq_content_id"
down_revision: str | None = "0007_mixed_source_method"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "hearings", sa.Column("sliq_content_id", sa.String(64), nullable=True)
    )
    op.create_index(
        "hearings_sliq_content_id_idx", "hearings", ["sliq_content_id"]
    )


def downgrade() -> None:
    op.drop_index("hearings_sliq_content_id_idx", table_name="hearings")
    op.drop_column("hearings", "sliq_content_id")
