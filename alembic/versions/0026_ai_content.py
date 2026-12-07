"""Core AI content: cited hearing recaps, moment source tag, spend ledger.

specs/core-ai-content.md moves hearing recaps and the moments generator into
this module. All additive:

- hearing_moments.source: 'legacy' for every existing row (written by the
  stategov-app job), 'core' for rows the worker's AI pass writes. Readers are
  unchanged; the tag is for the hand-off check and a clean rollback.
- hearing_recaps: one cited recap per hearing. Each sentence carries the
  transcript segments it came from. The old uncited hearings.summary_text is
  left in place but no longer served.
- ai_spend: one row per model call, with OpenRouter's reported cost, so each
  feature can stop at its weekly budget.
- ai_handoff_checks: the daily moments hand-off check (one row per day).

Revision ID: 0026_ai_content
Revises: 0025_speaker_v2_live
Create Date: 2026-10-26
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

revision: str = "0026_ai_content"
down_revision: str | None = "0025_speaker_v2_live"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "hearing_moments",
        sa.Column("source", sa.String(length=8), nullable=False, server_default="legacy"),
    )

    op.create_table(
        "hearing_recaps",
        sa.Column("id", sa.BigInteger(), autoincrement=True, primary_key=True),
        sa.Column(
            "hearing_id",
            UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("sentences", JSONB(), nullable=False),
        sa.Column("model", sa.String(length=64), nullable=False),
        sa.Column("prompt_version", sa.String(length=16), nullable=False),
        sa.Column("dropped", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "generated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )

    op.create_table(
        "ai_spend",
        sa.Column("id", sa.BigInteger(), autoincrement=True, primary_key=True),
        sa.Column("feature", sa.String(length=32), nullable=False),
        sa.Column("task", sa.String(length=16), nullable=False),
        sa.Column("model", sa.String(length=64), nullable=False),
        sa.Column("hearing_id", UUID(as_uuid=True), nullable=True),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ai_spend_feature_created_idx", "ai_spend", ["feature", "created_at"])

    op.create_table(
        "ai_handoff_checks",
        sa.Column("feature", sa.String(length=32), primary_key=True),
        sa.Column("check_date", sa.Date(), primary_key=True),
        sa.Column("eligible", sa.Integer(), nullable=False),
        sa.Column("covered", sa.Integer(), nullable=False),
        sa.Column("clean", sa.Boolean(), nullable=False),
        sa.Column("detail", JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    op.drop_table("ai_handoff_checks")
    op.drop_index("ai_spend_feature_created_idx", table_name="ai_spend")
    op.drop_table("ai_spend")
    op.drop_table("hearing_recaps")
    op.drop_column("hearing_moments", "source")
