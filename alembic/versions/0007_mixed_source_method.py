"""mixed source_method + mark_mixed confirmation action.

When the operator hears that a transcript_segments row covers two
different voices (AssemblyAI lumped them together), they need a way to
flag the segment as un-enrollable WITHOUT creating a junk identity to
attach it to. Before this revision the only path was assign-segments
with a free-text name like "mixed", which would create an
external_speakers row + voice_profile and (modulo MIN_SEGMENT_DURATION
filtering) start accumulating poisoned clips against it.

Two enum extensions:
  - transcript_segments.source_method: add 'mixed'
  - speaker_confirmations.action: add 'mark_mixed'

Also backfills the one orphan segment from the leak (idx=9 of hearing
ad821485-681f-4d12-a4d0-bfd33b03aa0e, currently source_method='manual'
with no identity link).

Revision ID: 0007_mixed_source_method
Revises: 0006_polymorphic_voice_profiles
Create Date: 2026-05-21

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0007_mixed_source_method"
down_revision: str | None = "0006_polymorphic_voice_profiles"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE transcript_segments "
        "DROP CONSTRAINT transcript_segments_source_method_check"
    )
    op.execute(
        "ALTER TABLE transcript_segments "
        "ADD CONSTRAINT transcript_segments_source_method_check "
        "CHECK (source_method IN ("
        "  'voice_match', 'evidence', 'manual', 'unknown', 'mixed'"
        "))"
    )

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

    # Backfill the orphan segment from the pre-0007 leak.
    op.execute(
        "UPDATE transcript_segments "
        "SET source_method = 'mixed' "
        "WHERE hearing_id = 'ad821485-681f-4d12-a4d0-bfd33b03aa0e' "
        "  AND idx = 9 "
        "  AND source_method = 'manual' "
        "  AND legislator_id IS NULL"
    )


def downgrade() -> None:
    # Revert the orphan segment back to 'manual' so it satisfies the
    # narrower constraint we restore below.
    op.execute(
        "UPDATE transcript_segments "
        "SET source_method = 'manual' "
        "WHERE source_method = 'mixed'"
    )
    op.execute(
        "ALTER TABLE transcript_segments "
        "DROP CONSTRAINT transcript_segments_source_method_check"
    )
    op.execute(
        "ALTER TABLE transcript_segments "
        "ADD CONSTRAINT transcript_segments_source_method_check "
        "CHECK (source_method IN ('voice_match', 'evidence', 'manual', 'unknown'))"
    )

    op.execute(
        "DELETE FROM speaker_confirmations WHERE action = 'mark_mixed'"
    )
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "DROP CONSTRAINT speaker_confirmations_action_check"
    )
    op.execute(
        "ALTER TABLE speaker_confirmations "
        "ADD CONSTRAINT speaker_confirmations_action_check "
        "CHECK (action IN ('approve', 'correct', 'split', 'skip', 'undo'))"
    )
