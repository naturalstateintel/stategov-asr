"""hearing_moments framing columns — V1 static 9x16 smart crop.

Additive columns for specs/clip-feed-vertical-crop.md, written by the worker's
framing pass. Every existing and new moment starts 'pending'; the pass moves it
to 'framed' (a full-height 9:16 window centered at ``crop_center_x``) only when
face detection clears the trust bar, else 'letterbox' (clients render the full
frame — product behavior, not an error) or 'failed' (analysis errored,
terminal). ``framing_detail`` is server-side diagnostics, never exposed.

Revision ID: 0020_moment_framing
Revises: 0019_hearing_moments
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0020_moment_framing"
down_revision: str | None = "0019_hearing_moments"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "hearing_moments",
        sa.Column(
            "framing_status", sa.String(length=16), nullable=False, server_default="pending"
        ),
    )
    op.add_column("hearing_moments", sa.Column("crop_center_x", sa.Float(), nullable=True))
    op.add_column(
        "hearing_moments", sa.Column("framing_confidence", sa.Float(), nullable=True)
    )
    op.add_column("hearing_moments", sa.Column("framing_detail", JSONB(), nullable=True))
    op.add_column(
        "hearing_moments",
        sa.Column("framed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_check_constraint(
        "hearing_moments_framing_status_check",
        "hearing_moments",
        "framing_status IN ('pending', 'framed', 'letterbox', 'failed')",
    )
    op.create_index(
        "hearing_moments_framing_pending_idx",
        "hearing_moments",
        ["framing_status"],
        postgresql_where=sa.text("framing_status = 'pending'"),
    )


def downgrade() -> None:
    op.drop_index("hearing_moments_framing_pending_idx", table_name="hearing_moments")
    op.drop_constraint(
        "hearing_moments_framing_status_check", "hearing_moments", type_="check"
    )
    op.drop_column("hearing_moments", "framed_at")
    op.drop_column("hearing_moments", "framing_detail")
    op.drop_column("hearing_moments", "framing_confidence")
    op.drop_column("hearing_moments", "crop_center_x")
    op.drop_column("hearing_moments", "framing_status")
