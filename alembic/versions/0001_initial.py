"""initial schema — hearings, transcript_segments, voice_profiles,
voice_enrollment_clips, speaker_review_queue, speaker_confirmations.

Revision ID: 0001_initial
Revises:
Create Date: 2026-05-11

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "hearings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "platform_scheduled_meeting_id",
            postgresql.UUID(as_uuid=True),
            nullable=True,
        ),
        sa.Column("arkleg_hearing_id", sa.String(128), nullable=True),
        sa.Column("committee_id_ext", sa.String(128), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("date", sa.Date(), nullable=True),
        sa.Column("video_url", sa.Text(), nullable=True),
        sa.Column("audio_url", sa.Text(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column(
            "ingest_status",
            sa.String(32),
            nullable=False,
            server_default="pending",
        ),
        sa.Column(
            "ingest_status_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("ingest_error", sa.Text(), nullable=True),
        sa.Column("assemblyai_transcript_id", sa.String(128), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "ingest_status IN ('pending','downloading','downloaded','transcribing',"
            "'matched','reviewed','failed')",
            name="hearings_ingest_status_check",
        ),
    )
    op.create_index(
        "hearings_platform_meeting_idx",
        "hearings",
        ["platform_scheduled_meeting_id"],
    )
    op.create_index(
        "hearings_arkleg_idx", "hearings", ["arkleg_hearing_id"]
    )
    op.create_index(
        "hearings_status_idx",
        "hearings",
        ["ingest_status", "ingest_status_at"],
    )

    op.create_table(
        "transcript_segments",
        sa.Column(
            "id", sa.BigInteger(), primary_key=True, autoincrement=True
        ),
        sa.Column(
            "hearing_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("diarization_label", sa.String(64), nullable=True),
        sa.Column(
            "legislator_id", postgresql.UUID(as_uuid=True), nullable=True
        ),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column(
            "source_method",
            sa.String(16),
            nullable=False,
            server_default="unknown",
        ),
        sa.Column("evidence", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "source_method IN ('voice_match','evidence','manual','unknown')",
            name="transcript_segments_source_method_check",
        ),
    )
    op.create_index(
        "transcript_segments_hearing_idx",
        "transcript_segments",
        ["hearing_id", "idx"],
        unique=True,
    )
    op.create_index(
        "transcript_segments_legislator_idx",
        "transcript_segments",
        ["legislator_id"],
        postgresql_where=sa.text("legislator_id IS NOT NULL"),
    )

    op.create_table(
        "voice_profiles",
        sa.Column(
            "legislator_id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
        ),
        sa.Column(
            "centroid",
            postgresql.ARRAY(postgresql.DOUBLE_PRECISION()),
            nullable=False,
        ),
        sa.Column(
            "sample_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "last_updated",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("notes", sa.Text(), nullable=True),
    )

    op.create_table(
        "voice_enrollment_clips",
        sa.Column(
            "id", sa.BigInteger(), primary_key=True, autoincrement=True
        ),
        sa.Column(
            "legislator_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "hearing_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("segment_idx", sa.Integer(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column(
            "embedding",
            postgresql.ARRAY(postgresql.DOUBLE_PRECISION()),
            nullable=False,
        ),
        sa.Column(
            "confirmed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("confirmed_by", sa.String(128), nullable=False),
    )
    op.create_index(
        "voice_enrollment_clips_legislator_idx",
        "voice_enrollment_clips",
        ["legislator_id"],
    )

    op.create_table(
        "speaker_review_queue",
        sa.Column(
            "id", sa.BigInteger(), primary_key=True, autoincrement=True
        ),
        sa.Column(
            "hearing_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("hearings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("diarization_label", sa.String(64), nullable=False),
        sa.Column("transcript_excerpt", sa.Text(), nullable=True),
        sa.Column("candidates", postgresql.JSONB(), nullable=True),
        sa.Column("clip_url", sa.Text(), nullable=True),
        sa.Column("clip_start_ms", sa.Integer(), nullable=True),
        sa.Column("clip_end_ms", sa.Integer(), nullable=True),
        sa.Column("utterance_count", sa.Integer(), nullable=True),
        sa.Column("total_duration_ms", sa.Integer(), nullable=True),
        sa.Column(
            "status",
            sa.String(16),
            nullable=False,
            server_default="pending",
        ),
        sa.Column(
            "resolved_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column("resolved_by", sa.String(128), nullable=True),
        sa.Column("resolution", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "status IN ('pending','resolved','skipped')",
            name="speaker_review_queue_status_check",
        ),
    )
    op.create_index(
        "speaker_review_queue_status_idx",
        "speaker_review_queue",
        ["status", "created_at"],
    )

    op.create_table(
        "speaker_confirmations",
        sa.Column(
            "id", sa.BigInteger(), primary_key=True, autoincrement=True
        ),
        sa.Column(
            "hearing_id", postgresql.UUID(as_uuid=True), nullable=False
        ),
        sa.Column("diarization_label", sa.String(64), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column(
            "legislator_id", postgresql.UUID(as_uuid=True), nullable=True
        ),
        sa.Column(
            "acted_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("acted_by", sa.String(128), nullable=False),
        sa.Column("detail", postgresql.JSONB(), nullable=True),
        sa.CheckConstraint(
            "action IN ('approve','correct','split','skip','undo')",
            name="speaker_confirmations_action_check",
        ),
    )
    op.create_index(
        "speaker_confirmations_hearing_idx",
        "speaker_confirmations",
        ["hearing_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "speaker_confirmations_hearing_idx", table_name="speaker_confirmations"
    )
    op.drop_table("speaker_confirmations")
    op.drop_index(
        "speaker_review_queue_status_idx", table_name="speaker_review_queue"
    )
    op.drop_table("speaker_review_queue")
    op.drop_index(
        "voice_enrollment_clips_legislator_idx",
        table_name="voice_enrollment_clips",
    )
    op.drop_table("voice_enrollment_clips")
    op.drop_table("voice_profiles")
    op.drop_index(
        "transcript_segments_legislator_idx", table_name="transcript_segments"
    )
    op.drop_index(
        "transcript_segments_hearing_idx", table_name="transcript_segments"
    )
    op.drop_table("transcript_segments")
    op.drop_index("hearings_status_idx", table_name="hearings")
    op.drop_index("hearings_arkleg_idx", table_name="hearings")
    op.drop_index("hearings_platform_meeting_idx", table_name="hearings")
    op.drop_table("hearings")
