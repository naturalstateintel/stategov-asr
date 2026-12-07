"""arkleg_hearing_slug — platform join key on media hearings

Step (d) of the media↔platform hearing join (C+aliases). See
`docs/media-platform-join-design.md`.

Media stores the same `(date, alias-resolved committee)` slug that
platform writes on `scheduled_meetings.arkleg_hearing_slug`. Join
between the two becomes a direct equality on the slug.

Revision ID: 0004_arkleg_hearing_slug
Revises: 0003_audio_url_mp4
Create Date: 2026-05-20

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004_arkleg_hearing_slug"
down_revision: str | None = "0003_audio_url_mp4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "hearings",
        sa.Column("arkleg_hearing_slug", sa.Text(), nullable=True),
    )
    op.create_index(
        "ix_hearings_arkleg_hearing_slug",
        "hearings",
        ["arkleg_hearing_slug"],
        postgresql_where=sa.text("arkleg_hearing_slug IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_hearings_arkleg_hearing_slug", table_name="hearings")
    op.drop_column("hearings", "arkleg_hearing_slug")
