"""speaker_review_queue.embeddings — preserve per-label ECAPA embeddings
so confirm-time can enroll without re-extracting from audio.

Worker enqueues an unmatched diarization label with up to ~10 192-dim
embeddings already computed. Storing them inline (JSONB) lets the
admin /approve and /correct paths insert voice_enrollment_clips rows
and recentroid voice_profiles in a sub-second DB write.

Existing rows get NULL; admin falls back to re-extracting from
clip_url for those (or the backfill script populates them once).

Revision ID: 0005_review_queue_embeddings
Revises: 0004_arkleg_hearing_slug
Create Date: 2026-05-20

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0005_review_queue_embeddings"
down_revision: str | None = "0004_arkleg_hearing_slug"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "speaker_review_queue",
        sa.Column("embeddings", JSONB(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("speaker_review_queue", "embeddings")
