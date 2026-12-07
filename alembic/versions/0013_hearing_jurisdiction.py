"""Add `jurisdiction` to hearings — scope media by state (AR / MS / ...).

The media module was Arkansas-only and had no state notion. The MS YouTube
ingest (infrastructure/vps-worker/ms_video_downloader.py) needs its hearings
tagged so they can be filtered/served per state. This adds a `jurisdiction`
String(8) NOT NULL column with server_default 'AR' — so every existing row AND
the AR VPS worker (which never sends a jurisdiction) stay 'AR' with no code
change. The MS worker sends 'MS'. Mirrors platform-api migration 0025.

Adding a column with a constant server_default is a metadata-only operation on
PG 11+ (no table rewrite), safe on the live media DB. Additive + reversible.

Revision ID: 0013_hearing_jurisdiction
Revises: 0012_rematch_audit_action
Create Date: 2026-06-08
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0013_hearing_jurisdiction"
down_revision: str | None = "0012_rematch_audit_action"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "hearings",
        sa.Column(
            "jurisdiction",
            sa.String(8),
            nullable=False,
            server_default="AR",
        ),
    )
    op.create_index("ix_hearings_jurisdiction", "hearings", ["jurisdiction"])


def downgrade() -> None:
    op.drop_index("ix_hearings_jurisdiction", table_name="hearings")
    op.drop_column("hearings", "jurisdiction")
