"""hearings.summary_* — per-hearing AI recap (summary), generated elsewhere.

Additive, nullable columns. The summary is produced by an external app-side
agent that POSTs it into the admin write endpoint; this module never generates
it. ``summary_text`` is the recap prose, ``summary_model`` records which model
wrote it, and ``summary_generated_at`` is the timezone-aware write time. NULL
for every hearing until a summary is set.

Revision ID: 0017_hearing_summary
Revises: 0016_segment_words
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0017_hearing_summary"
down_revision: str | None = "0016_segment_words"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("hearings", sa.Column("summary_text", sa.Text(), nullable=True))
    op.add_column("hearings", sa.Column("summary_model", sa.String(length=64), nullable=True))
    op.add_column(
        "hearings",
        sa.Column("summary_generated_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("hearings", "summary_generated_at")
    op.drop_column("hearings", "summary_model")
    op.drop_column("hearings", "summary_text")
