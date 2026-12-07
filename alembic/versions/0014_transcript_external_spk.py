"""Add `external_speaker_id` to transcript_segments + transcript_turns.

A transcript segment could only carry a `legislator_id`, so non-legislator
speakers (witnesses, agency officials, the public) had nowhere to be recorded —
they couldn't be shown by name or auto-attributed by the re-match sweep. This
adds a nullable `external_speaker_id` (parallel to legislator_id — app-level join
to external_speakers, no FK by the module-isolation convention) to both the raw
segments and the readability-turn cache, each with a partial index mirroring the
legislator_id pattern.

Adding a nullable column is metadata-only on PG 11+ (no table rewrite) — safe on
the live media DB. Additive + reversible.

Revision ID: 0014_transcript_external_spk
Revises: 0013_hearing_jurisdiction
Create Date: 2026-06-09
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

from alembic import op

revision: str = "0014_transcript_external_spk"
down_revision: str | None = "0013_hearing_jurisdiction"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("transcript_segments", "transcript_turns")


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(
            table,
            sa.Column("external_speaker_id", UUID(as_uuid=True), nullable=True),
        )
        op.create_index(
            f"{table}_external_speaker_idx",
            table,
            ["external_speaker_id"],
            postgresql_where=sa.text("external_speaker_id IS NOT NULL"),
        )


def downgrade() -> None:
    for table in _TABLES:
        op.drop_index(f"{table}_external_speaker_idx", table_name=table)
        op.drop_column(table, "external_speaker_id")
