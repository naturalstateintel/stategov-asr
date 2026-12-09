"""hearing_stage_events: when each hearing first reached each post-meeting stage.

Measure-first step of the post-meeting speedup (W106B spec section 4.0). One
row per (hearing, stage); stages.record inserts or ignores, so the first
arrival is kept. `at` also drives the `updated_since` cursor on the public
hearing and moment lists.

Lock-safe: a new, empty table. The only lock on an existing table is the
foreign key's SHARE ROW EXCLUSIVE on `hearings`, held for the create only,
and bounded by lock_timeout so a busy hearings table fails the migration fast
instead of queueing every reader behind it. Downgrade drops the table.

Revision ID: 0031_hearing_stage_events
Revises: 0030_provisional_status
Create Date: 2026-12-11
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

revision: str = "0031_hearing_stage_events"
down_revision: str | None = "0030_provisional_status"
branch_labels = None
depends_on = None

STAGES = (
    "live_ended",
    "vod_final",
    "downloaded",
    "ready",
    "transcript_ready",
    "matched",
    "speaker_v2_done",
    "moments_done",
    "clip_snapshot",
)


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '15s'")
    op.create_table(
        "hearing_stage_events",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "hearing_id",
            UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("detail", JSONB(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint("hearing_id", "stage", name="hearing_stage_events_hearing_stage_key"),
        sa.CheckConstraint(
            "stage IN (" + ", ".join(f"'{v}'" for v in STAGES) + ")",
            name="hearing_stage_events_stage_check",
        ),
    )
    op.create_index("hearing_stage_events_at_idx", "hearing_stage_events", ["at"])
    op.create_index("hearing_stage_events_stage_at_idx", "hearing_stage_events", ["stage", "at"])


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '15s'")
    op.drop_index("hearing_stage_events_stage_at_idx", table_name="hearing_stage_events")
    op.drop_index("hearing_stage_events_at_idx", table_name="hearing_stage_events")
    op.drop_table("hearing_stage_events")
