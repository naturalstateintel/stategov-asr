"""speaker-ID v2 shadow tables: voice_library_v2 + speaker_v2_turns

voice_library_v2  per-identity, per-hearing trimmed centroid of anchor turns
                  (weak rule: intro, or a lone text cue). The cross-hearing voice library.
speaker_v2_turns  the v2 pathway's per-turn naming decisions, kept apart from
                  transcript_segments so shadow output is inert and reversible.

Centroids are float4[] (192-d ECAPA), not pgvector: the library is small and is
always loaded whole, so there is nothing to index, and the ORM test schema stays
pgvector-free.

NOTE deploy: media migrations are applied MANUALLY on Railway (see 0018).

Revision ID: 0023_speaker_v2
Revises: 0022_voice_profile_trust
Create Date: 2026-10-18
"""
from __future__ import annotations

from alembic import op

revision: str = "0023_speaker_v2"
down_revision: str | None = "0022_voice_profile_trust"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE voice_library_v2 (
            id BIGSERIAL PRIMARY KEY,
            -- 'leg:<legislator uuid>' | 'ext:<normalized name>'
            identity_key TEXT NOT NULL,
            display_name TEXT NOT NULL,
            legislator_id UUID,
            hearing_id UUID NOT NULL REFERENCES hearings(id) ON DELETE CASCADE,
            centroid REAL[] NOT NULL,
            n_turns INTEGER NOT NULL,
            source VARCHAR(16) NOT NULL DEFAULT 'anchor',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_voice_library_v2_key UNIQUE (identity_key, hearing_id)
        )
        """
    )
    op.execute("CREATE INDEX voice_library_v2_hearing_idx ON voice_library_v2 (hearing_id)")
    op.execute(
        """
        CREATE TABLE speaker_v2_turns (
            id BIGSERIAL PRIMARY KEY,
            hearing_id UUID NOT NULL REFERENCES hearings(id) ON DELETE CASCADE,
            -- transcript_segments.idx
            segment_idx INTEGER NOT NULL,
            identity_key TEXT NOT NULL,
            display_name TEXT NOT NULL,
            legislator_id UUID,
            -- anchor | weak-text | voice-in | voice-lib | cluster | ccen-in | ccen-lib | chair
            method VARCHAR(32) NOT NULL,
            score DOUBLE PRECISION,
            run_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_speaker_v2_turns_seg UNIQUE (hearing_id, segment_idx)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE speaker_v2_turns")
    op.execute("DROP TABLE voice_library_v2")
