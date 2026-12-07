"""Speaker proposals keep a fingerprint of each segment they point at.

Additive: one nullable JSONB column, {idx: "start_ms:text hash"}. A
re-transcription rewrites a hearing's segments in place under the same ids,
so an index alone can land a proposal on a different line. Cards keep the
same fingerprints in `review_cards.meta`.

Revision ID: 0029_proposal_prints
Revises: 0028_proposal_issuer
Create Date: 2026-10-26
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision: str = "0029_proposal_prints"
down_revision: str | None = "0028_proposal_issuer"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("speaker_proposals", sa.Column("segment_prints", JSONB, nullable=True))


def downgrade() -> None:
    op.drop_column("speaker_proposals", "segment_prints")
