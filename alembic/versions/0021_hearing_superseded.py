"""hearings.superseded_by_hearing_id — duplicate-hearing supersede marker.

The VPS/SLIQ ingester emits inconsistent `arkleg_hearing_id` slugs for the
same physical hearing (punctuation + truncation differences), so the
`on_conflict(arkleg_hearing_id)` upsert inserts a second row. Fix strategy is
supersede-not-delete: the duplicate row gets `superseded_by_hearing_id`
pointing at the canonical row and every public read filters `IS NULL`.
Reversible, lossless, no dangling child-table refs. NULL = canonical/visible.

Revision ID: 0021_hearing_superseded
Revises: 0020_moment_framing
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision: str = "0021_hearing_superseded"
down_revision: str | None = "0020_moment_framing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # App-level self-reference (no hard FK — matches the module's habit of
    # app-level joins; also keeps a canonical-row delete from cascading).
    op.add_column(
        "hearings",
        sa.Column("superseded_by_hearing_id", UUID(as_uuid=True), nullable=True),
    )
    op.create_index(
        "hearings_superseded_by_idx",
        "hearings",
        ["superseded_by_hearing_id"],
        postgresql_where=sa.text("superseded_by_hearing_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("hearings_superseded_by_idx", table_name="hearings")
    op.drop_column("hearings", "superseded_by_hearing_id")
