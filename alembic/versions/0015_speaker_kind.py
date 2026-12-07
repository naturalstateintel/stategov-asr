"""external_speakers.kind + hearing_witnesses.source (operator witness tagging).

- ``external_speakers.kind`` — who the speaker is ('witness' | 'agency' |
  'lobbyist' | 'citizen'); NULL = untyped (every pre-existing row).
- ``hearing_witnesses.source`` — 'sliq' (agenda capture) vs 'operator'
  (tagged from the correction dialog). The SLIQ capture's DELETE-then-INSERT
  now scopes to source='sliq' so operator rows survive a re-capture.

Revision ID: 0015_speaker_kind
Revises: 0014_transcript_external_spk
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0015_speaker_kind"
down_revision: str | None = "0014_transcript_external_spk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("external_speakers", sa.Column("kind", sa.Text(), nullable=True))
    op.add_column(
        "hearing_witnesses",
        sa.Column("source", sa.Text(), nullable=False, server_default="sliq"),
    )


def downgrade() -> None:
    op.drop_column("hearing_witnesses", "source")
    op.drop_column("external_speakers", "kind")
