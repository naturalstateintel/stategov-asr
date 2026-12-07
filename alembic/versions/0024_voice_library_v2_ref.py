"""voice_library_v2: rows that come from no prod hearing (archive enrollment)

Archived committee video enrolled offline (self-hosted ASR and ECAPA on our own
machines) has no row in `hearings`, so `hearing_id` becomes nullable and such
rows carry `ref` instead (e.g. 'arc-30908', the archive meeting id). Every row
has one or the other. One row per (identity, ref), like (identity, hearing).
Leave-one-hearing-out is unchanged: an archive row never belongs to the hearing
being named, so it always counts.

NOTE deploy: media migrations are applied MANUALLY on Railway (see 0018).

Revision ID: 0024_voice_library_v2_ref
Revises: 0023_speaker_v2
Create Date: 2026-10-19
"""
from __future__ import annotations

from alembic import op

revision: str = "0024_voice_library_v2_ref"
down_revision: str | None = "0023_speaker_v2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE voice_library_v2 ALTER COLUMN hearing_id DROP NOT NULL")
    op.execute("ALTER TABLE voice_library_v2 ADD COLUMN ref TEXT")
    op.execute(
        "ALTER TABLE voice_library_v2 ADD CONSTRAINT ck_voice_library_v2_origin "
        "CHECK (hearing_id IS NOT NULL OR ref IS NOT NULL)"
    )
    op.execute(
        "CREATE UNIQUE INDEX uq_voice_library_v2_ref ON voice_library_v2 (identity_key, ref) "
        "WHERE ref IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DELETE FROM voice_library_v2 WHERE hearing_id IS NULL")
    op.execute("DROP INDEX uq_voice_library_v2_ref")
    op.execute("ALTER TABLE voice_library_v2 DROP CONSTRAINT ck_voice_library_v2_origin")
    op.execute("ALTER TABLE voice_library_v2 DROP COLUMN ref")
    op.execute("ALTER TABLE voice_library_v2 ALTER COLUMN hearing_id SET NOT NULL")
