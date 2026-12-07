"""Audit the unsupervised re-match: add 'rematch' to the confirmation actions.

The trickle-loop re-match (worker + CLI) now writes a speaker_confirmations row
(action='rematch', acted_by='auto-rematch') for every auto-attribution, so
automated writes sit in the same audit trail as human verdicts. This widens the
action CHECK constraint to allow the new value. Additive + reversible.

MUST be applied to prod BEFORE the worker that writes 'rematch' rows deploys —
otherwise those inserts fail the old CHECK.

Revision ID: 0012_rematch_audit_action
Revises: 0011_negative_filter
Create Date: 2026-06-08
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0012_rematch_audit_action"
down_revision: str | None = "0011_negative_filter"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ACTIONS_NEW = (
    "approve", "correct", "split", "skip", "undo", "mark_mixed", "reject", "rematch",
)
_ACTIONS_OLD = (
    "approve", "correct", "split", "skip", "undo", "mark_mixed", "reject",
)


def _set_check(actions: tuple[str, ...]) -> None:
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "DROP CONSTRAINT speaker_confirmations_action_check"
    )
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "ADD CONSTRAINT speaker_confirmations_action_check "
        "CHECK (action IN (" + ", ".join(f"'{a}'" for a in actions) + "))"
    )


def upgrade() -> None:
    _set_check(_ACTIONS_NEW)


def downgrade() -> None:
    op.execute("DELETE FROM speaker_confirmations WHERE action = 'rematch'")
    _set_check(_ACTIONS_OLD)
