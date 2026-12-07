"""Negative filter: per-label rejected voice profiles + 'reject' confirmation.

The operator can say "this cluster is NOT <candidate>" without knowing who it is
(a No button). We persist the rejected voice_profile_ids on the queue row so the
identity is never suggested again for that label and a re-match never auto-attributes
it there. Also adds 'reject' to the confirmation audit-log actions.

Revision ID: 0011_negative_filter
Revises: 0009_post_transcription
Create Date: 2026-06-08
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0011_negative_filter"
down_revision: str | None = "0009_post_transcription"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "speaker_review_queue",
        sa.Column(
            "rejected_profile_ids",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "DROP CONSTRAINT speaker_confirmations_action_check"
    )
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "ADD CONSTRAINT speaker_confirmations_action_check "
        "CHECK (action IN ("
        "  'approve', 'correct', 'split', 'skip', 'undo', 'mark_mixed', 'reject'"
        "))"
    )


def downgrade() -> None:
    op.execute("DELETE FROM speaker_confirmations WHERE action = 'reject'")
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "DROP CONSTRAINT speaker_confirmations_action_check"
    )
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "ADD CONSTRAINT speaker_confirmations_action_check "
        "CHECK (action IN ("
        "  'approve', 'correct', 'split', 'skip', 'undo', 'mark_mixed'"
        "))"
    )
    op.drop_column("speaker_review_queue", "rejected_profile_ids")
