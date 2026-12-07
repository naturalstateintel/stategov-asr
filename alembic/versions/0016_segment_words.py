"""transcript_segments.words — per-word timing captured from AssemblyAI.

Additive, nullable JSONB. AssemblyAI already returns word-level timing for free
in each utterance's ``words`` list; we used to drop it. Persisting it lets the
sub-segment split snap to a real word boundary instead of interpolating from a
character offset (see SplitSegmentPayload), and unblocks word-level features
later. NULL for every pre-existing row and for ported v1 transcripts.

Revision ID: 0016_segment_words
Revises: 0015_speaker_kind
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0016_segment_words"
down_revision: str | None = "0015_speaker_kind"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "transcript_segments",
        sa.Column("words", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("transcript_segments", "words")
