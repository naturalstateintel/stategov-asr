"""Speaker proposals record which Clerk instance signed the proposer in.

Additive: one nullable column. A Clerk user id is only unique inside its
instance, so the proposer is (issuer, user id), as The Floor's dev instance
and the family's production instance (D20) both reach the reader route.

Revision ID: 0028_proposal_issuer
Revises: 0027_review_cards
Create Date: 2026-10-26
"""
from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0028_proposal_issuer"
down_revision: str | None = "0027_review_cards"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("speaker_proposals", sa.Column("proposer_issuer", sa.String(256), nullable=True))


def downgrade() -> None:
    op.drop_column("speaker_proposals", "proposer_issuer")
