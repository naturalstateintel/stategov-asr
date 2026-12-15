"""Separate corroborated speaker names from human verdicts."""
from alembic import op

revision = "0032_verified_auto_method"
down_revision = "0031_hearing_stage_events"
branch_labels = None
depends_on = None

OLD = ("voice_match", "evidence", "manual", "unknown", "mixed", "speaker_v2")
NEW = (*OLD, "verified_auto")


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
        "UPDATE transcript_segments SET source_method='speaker_v2', "
        "evidence=evidence - 'verification' WHERE source_method='verified_auto'"
    )
    _check(OLD)
