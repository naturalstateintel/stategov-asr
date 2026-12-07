"""hearing_moments — ranked notable moments per hearing (the clip-feed artifact).

New table, purely additive. Moments are GENERATED ELSEWHERE: an app-side agent
runs the moment-ranking pass over the transcript and POSTs the finished set into
the admin write endpoint (replace-all per hearing); this module never calls an
LLM. Each row carries the trust-contract fields from specs/clip-feed.md: a
neutral descriptive title, a verbatim quote rebuilt from the real transcript
segments in ``seg_start_idx..seg_end_idx``, and speaker ids set only when the
verified-speaker confidence gate passed (both NULL = unidentified).

Revision ID: 0019_hearing_moments
Revises: 0018_segment_embeddings
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision: str = "0019_hearing_moments"
down_revision: str | None = "0018_segment_embeddings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "hearing_moments",
        sa.Column("id", sa.BigInteger(), autoincrement=True, primary_key=True),
        sa.Column(
            "hearing_id",
            UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("seg_start_idx", sa.Integer(), nullable=False),
        sa.Column("seg_end_idx", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(length=24), nullable=False, server_default="other"),
        sa.Column("bill", sa.Text(), nullable=True),
        sa.Column("disposition", sa.String(length=16), nullable=True),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("legislator_id", UUID(as_uuid=True), nullable=True),
        sa.Column("external_speaker_id", UUID(as_uuid=True), nullable=True),
        sa.Column("speaker_confidence", sa.Float(), nullable=True),
        sa.Column(
            "source_method", sa.String(length=16), nullable=False, server_default="unknown"
        ),
        sa.Column("score", sa.Float(), nullable=False, server_default="0"),
        sa.Column("why", sa.Text(), nullable=True),
        sa.Column("model", sa.String(length=64), nullable=True),
        sa.Column(
            "generated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "kind IN ('bill_discussion', 'disposition', 'member_remarks', "
            "'testimony', 'other')",
            name="hearing_moments_kind_check",
        ),
        sa.CheckConstraint(
            "disposition IS NULL OR disposition IN "
            "('passed', 'failed', 'held', 'no-vote')",
            name="hearing_moments_disposition_check",
        ),
        sa.CheckConstraint("start_ms < end_ms", name="hearing_moments_span_check"),
    )
    op.create_index(
        "hearing_moments_hearing_idx_uq",
        "hearing_moments",
        ["hearing_id", "idx"],
        unique=True,
    )
    op.create_index(
        "hearing_moments_legislator_idx",
        "hearing_moments",
        ["legislator_id"],
        postgresql_where=sa.text("legislator_id IS NOT NULL"),
    )
    op.create_index(
        "hearing_moments_bill_idx",
        "hearing_moments",
        ["bill"],
        postgresql_where=sa.text("bill IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("hearing_moments_bill_idx", table_name="hearing_moments")
    op.drop_index("hearing_moments_legislator_idx", table_name="hearing_moments")
    op.drop_index("hearing_moments_hearing_idx_uq", table_name="hearing_moments")
    op.drop_table("hearing_moments")
