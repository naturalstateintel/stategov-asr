"""transcript_segments.source_method gains 'speaker_v2' (v2 live mode)

Speaker-ID v2 in live mode (SPEAKER_V2_MODE=live, speakers/v2/live.py) writes
its auto-tier names onto still-unknown segments with their own source_method,
so every such name is told apart from a human verdict and from v1, and can be
reverted by that value alone. Widening the CHECK is all this does; nothing is
written until the mode is switched on (Tal's call).

NOTE deploy: media-api-web runs `alembic upgrade head` as its Railway preDeploy,
so pushing this to main applied it to prod (2026-10-19). The older "applied
MANUALLY" notes (0018 to 0024) are out of date on that point.

Revision ID: 0025_speaker_v2_live
Revises: 0024_voice_library_v2_ref
Create Date: 2026-10-19
"""
from __future__ import annotations

from alembic import op

revision: str = "0025_speaker_v2_live"
down_revision: str | None = "0024_voice_library_v2_ref"
branch_labels = None
depends_on = None

OLD = ("voice_match", "evidence", "manual", "unknown", "mixed")
NEW = (*OLD, "speaker_v2")


def _check(values: tuple[str, ...]) -> None:
    op.execute("ALTER TABLE transcript_segments DROP CONSTRAINT transcript_segments_source_method_check")
    op.execute(
        "ALTER TABLE transcript_segments ADD CONSTRAINT transcript_segments_source_method_check "
        "CHECK (source_method IN (" + ", ".join(f"'{v}'" for v in values) + "))"
    )


def upgrade() -> None:
    _check(NEW)


def downgrade() -> None:
    op.execute(
        "UPDATE transcript_segments SET source_method='unknown', legislator_id=NULL, "
        "external_speaker_id=NULL, confidence=(evidence->>'prior_confidence')::float, evidence=NULL "
        "WHERE source_method='speaker_v2'"
    )
    _check(OLD)
