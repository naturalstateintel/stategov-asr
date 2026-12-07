"""Speaker-turn readability cache.

Adds `transcript_turns` (reader-sized groups of consecutive same-speaker
utterances) + a nullable `transcript_segments.turn_id` link. Additive and
nullable: raw utterances stay the source of truth; turns are a rebuildable cache
(speakers/turns.py). Existing rows are unaffected until backfilled via
scripts/backfill_turns.py; new hearings get turns from the worker.

Revision ID: 0010_transcript_turns
Revises: 0009_attribution_provenance
Create Date: 2026-06-05

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010_transcript_turns"
down_revision: str | None = "0009_attribution_provenance"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "transcript_turns",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "hearing_id",
            sa.dialects.postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("diarization_label", sa.String(64), nullable=True),
        sa.Column(
            "legislator_id", sa.dialects.postgresql.UUID(as_uuid=True), nullable=True
        ),
        sa.Column(
            "source_method", sa.String(16), nullable=False, server_default="unknown"
        ),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("seg_start_idx", sa.Integer(), nullable=False),
        sa.Column("seg_end_idx", sa.Integer(), nullable=False),
        sa.Column("utterance_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "transcript_turns_hearing_idx",
        "transcript_turns",
        ["hearing_id", "turn_index"],
        unique=True,
    )
    op.add_column(
        "transcript_segments",
        sa.Column(
            "turn_id",
            sa.BigInteger(),
            sa.ForeignKey("transcript_turns.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index(
        "transcript_segments_turn_idx", "transcript_segments", ["turn_id"]
    )


def downgrade() -> None:
    op.drop_index("transcript_segments_turn_idx", table_name="transcript_segments")
    op.drop_column("transcript_segments", "turn_id")
    op.drop_index("transcript_turns_hearing_idx", table_name="transcript_turns")
    op.drop_table("transcript_turns")
