"""Index attribution provenance for per-identity rollback.

Every `voice_match` now stamps `transcript_segments.evidence` with
`{voice_profile_id, similarity, model_version, matched_at}` (worker.py +
rematch.py). This expression index makes "find every segment attributed via
profile X" a fast lookup, so rolling back one legislator becomes a SCOPED
re-match instead of a full one. Partial (evidence IS NOT NULL) keeps it small.

Revision ID: 0009_attribution_provenance
Revises: 0008_sliq_content_id
Create Date: 2026-06-05

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0009_attribution_provenance"
down_revision: str | None = "0008_sliq_content_id"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS transcript_segments_evidence_profile_idx "
        "ON transcript_segments ((evidence->>'voice_profile_id')) "
        "WHERE evidence IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS transcript_segments_evidence_profile_idx")
