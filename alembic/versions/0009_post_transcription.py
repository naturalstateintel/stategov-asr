"""Post-transcription substrate spine: witnesses, chapters, review queue, flags.

Additive migration shared by the substrate-quality workstreams (W1-W4). It adds
the shared post-transcription tables + columns so all four passes deploy
atomically against one alembic head:

  - ``hearing_witnesses``   — SLIQ clerk witness rows (W2; populated now).
  - ``hearing_chapters``    — LLM/SLIQ chapter timeline (W4; spine now, populated
                              by a later phase).
  - ``entity_review_queue`` — entity-correction review stub (W3; later phase).
  - ``transcript_segments.text_corrections`` JSONB — per-segment correction
                              provenance (W3; later phase).
  - ``hearings.post_processing_flags`` JSONB DEFAULT '{}' — idempotency gate for
                              ``run_post_transcription_passes`` (W1-W4).

Purely additive — no existing column/row is altered, so it is safe to apply
ahead of the code that writes the new columns.

Revision ID: 0009_post_transcription
Revises: 0010_transcript_turns
Create Date: 2026-06-05

Re-chained 2026-06-07 during the gitea↔github reconcile: this revision was
authored off 0008_sliq_content_id, but the github line independently added
0009_attribution_provenance → 0010_transcript_turns. To keep a single linear
alembic head (the media Procfile runs ``alembic upgrade head``), down_revision
now points at 0010_transcript_turns. The id keeps its ``0009_`` prefix to match
the docs; alembic resolves order by the revision graph, not the filename.

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "0009_post_transcription"
down_revision: str | None = "0010_transcript_turns"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # --- hearings.post_processing_flags (shared idempotency gate) ---------
    op.add_column(
        "hearings",
        sa.Column(
            "post_processing_flags",
            JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    # --- transcript_segments.text_corrections (W3 spine) -----------------
    op.add_column(
        "transcript_segments",
        sa.Column("text_corrections", JSONB(), nullable=True),
    )

    # --- hearing_witnesses (W2) ------------------------------------------
    op.create_table(
        "hearing_witnesses",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "hearing_id",
            sa.dialects.postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("org", sa.Text(), nullable=True),
        sa.Column("start_seconds", sa.Float(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("agenda_position", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "hearing_witnesses_hearing_idx",
        "hearing_witnesses",
        ["hearing_id", "agenda_position"],
    )

    # --- hearing_chapters (W4 spine; populated by a later phase) ----------
    op.create_table(
        "hearing_chapters",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "hearing_id",
            sa.dialects.postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("bill", sa.Text(), nullable=True),
        sa.Column("offset_s", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(16), nullable=False, server_default="llm"),
        sa.Column("model", sa.String(32), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        # Server-side only — never user-facing.
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("hearing_id", "idx", name="hearing_chapters_hearing_idx_uq"),
    )
    op.create_index(
        "hearing_chapters_hearing_idx", "hearing_chapters", ["hearing_id"]
    )

    # --- entity_review_queue (W3 stub; drained by a later phase) ----------
    op.create_table(
        "entity_review_queue",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "hearing_id",
            sa.dialects.postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("segment_idx", sa.Integer(), nullable=False),
        sa.Column("raw_token", sa.Text(), nullable=False),
        sa.Column("context", sa.Text(), nullable=True),
        sa.Column("candidates", JSONB(), nullable=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("resolved_replacement", sa.Text(), nullable=True),
        sa.Column("resolved_by", sa.String(128), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'resolved', 'skipped')",
            name="entity_review_queue_status_check",
        ),
    )
    op.create_index(
        "entity_review_queue_status_idx",
        "entity_review_queue",
        ["status", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "entity_review_queue_status_idx", table_name="entity_review_queue"
    )
    op.drop_table("entity_review_queue")

    op.drop_index("hearing_chapters_hearing_idx", table_name="hearing_chapters")
    op.drop_table("hearing_chapters")

    op.drop_index("hearing_witnesses_hearing_idx", table_name="hearing_witnesses")
    op.drop_table("hearing_witnesses")

    op.drop_column("transcript_segments", "text_corrections")
    op.drop_column("hearings", "post_processing_flags")
