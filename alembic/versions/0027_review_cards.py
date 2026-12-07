"""Swipe review: one queue of yes/no cards, its audit log, reader proposals.

All additive (nothing existing is altered):

- review_cards: one card = one decision on exactly one hearing. Decks are
  filters over it (auto_spot, misheard, rename, entity). `dedupe_key` is
  content based and unique, so a proposal Tal rejected is never queued again.
  `prior` holds what a verdict replaced, so undo puts it back exactly.
- review_card_events: every confirm, reject, skip and undo, with who and when.
- speaker_proposals: a signed-in reader's rename sent from The Floor
  (specs/shared-speaker-corrections.md). A tip, never a fact: it reaches the
  transcript only when a reviewer confirms its card.

Revision ID: 0027_review_cards
Revises: 0026_ai_content
Create Date: 2026-10-26
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

from alembic import op

revision: str = "0027_review_cards"
down_revision: str | None = "0026_ai_content"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "review_cards",
        sa.Column("id", sa.BigInteger(), autoincrement=True, primary_key=True),
        sa.Column("deck", sa.String(length=16), nullable=False),
        sa.Column("kind", sa.String(length=8), nullable=False),
        sa.Column(
            "hearing_id",
            UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("segment_idxs", ARRAY(sa.Integer()), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("proposed_name", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=True),
        sa.Column("legislator_id", UUID(as_uuid=True), nullable=True),
        sa.Column("external_speaker_id", UUID(as_uuid=True), nullable=True),
        sa.Column("identity_key", sa.Text(), nullable=True),
        sa.Column("raw_token", sa.Text(), nullable=True),
        sa.Column("replacement", sa.Text(), nullable=True),
        sa.Column("evidence", sa.Text(), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_ref", sa.Text(), nullable=True),
        sa.Column("dedupe_key", sa.Text(), nullable=False, unique=True),
        sa.Column("sort_key", sa.Float(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(length=12), nullable=False, server_default="pending"),
        sa.Column("verdict_by", sa.String(length=128), nullable=True),
        sa.Column("verdict_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("prior", JSONB(), nullable=True),
        sa.Column("meta", JSONB(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "deck IN ('auto_spot', 'misheard', 'rename', 'entity')", name="review_cards_deck_check"
        ),
        sa.CheckConstraint("kind IN ('speaker', 'text')", name="review_cards_kind_check"),
        sa.CheckConstraint(
            "status IN ('pending', 'confirmed', 'rejected', 'skipped', 'stale', 'withdrawn')",
            name="review_cards_status_check",
        ),
    )
    op.create_index("review_cards_deck_status_idx", "review_cards", ["deck", "status", "sort_key"])
    op.create_index("review_cards_hearing_idx", "review_cards", ["hearing_id"])

    op.create_table(
        "review_card_events",
        sa.Column("id", sa.BigInteger(), autoincrement=True, primary_key=True),
        sa.Column(
            "card_id",
            sa.BigInteger(),
            sa.ForeignKey("review_cards.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("action", sa.String(length=12), nullable=False),
        sa.Column("acted_by", sa.String(length=128), nullable=False),
        sa.Column(
            "acted_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("detail", JSONB(), nullable=True),
    )
    op.create_index(
        "review_card_events_by_idx", "review_card_events", ["acted_by", "acted_at"]
    )

    op.create_table(
        "speaker_proposals",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("proposer", sa.String(length=128), nullable=False),
        sa.Column("proposer_org", sa.String(length=128), nullable=True),
        sa.Column(
            "hearing_id",
            UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("segment_idxs", ARRAY(sa.Integer()), nullable=False),
        sa.Column("scope", sa.String(length=8), nullable=False),
        sa.Column("name", sa.Text(), nullable=True),
        sa.Column("legislator_id", UUID(as_uuid=True), nullable=True),
        sa.Column("not_this_person", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("status", sa.String(length=12), nullable=False, server_default="pending"),
        sa.Column(
            "card_id",
            sa.BigInteger(),
            sa.ForeignKey("review_cards.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'accepted', 'rejected', 'withdrawn', 'paused', 'stale')",
            name="speaker_proposals_status_check",
        ),
    )
    op.create_index(
        "speaker_proposals_proposer_idx", "speaker_proposals", ["proposer", "created_at"]
    )
    op.create_index("speaker_proposals_card_idx", "speaker_proposals", ["card_id"])


def downgrade() -> None:
    op.drop_index("speaker_proposals_card_idx", table_name="speaker_proposals")
    op.drop_index("speaker_proposals_proposer_idx", table_name="speaker_proposals")
    op.drop_table("speaker_proposals")
    op.drop_index("review_card_events_by_idx", table_name="review_card_events")
    op.drop_table("review_card_events")
    op.drop_index("review_cards_hearing_idx", table_name="review_cards")
    op.drop_index("review_cards_deck_status_idx", table_name="review_cards")
    op.drop_table("review_cards")
