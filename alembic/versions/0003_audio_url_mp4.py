"""rewrite v1-port audio_url from .mp3 to .mp4

The v1 Firestore port wrote audio_url with a `.mp3` suffix, but Bunny
only stores the `.mp4` (audio is demuxed by ffmpeg in the worker).
Rewrites the suffix on existing rows so the worker can find the file.

Revision ID: 0003_audio_url_mp4
Revises: 0002_arkleg_id_unique
Create Date: 2026-05-13

"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0003_audio_url_mp4"
down_revision: str | None = "0002_arkleg_id_unique"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        UPDATE hearings
        SET audio_url = REPLACE(audio_url, '.mp3', '.mp4')
        WHERE audio_url LIKE '%arkleg-state.b-cdn.net%.mp3'
        """
    )


def downgrade() -> None:
    op.execute(
        """
        UPDATE hearings
        SET audio_url = REPLACE(audio_url, '.mp4', '.mp3')
        WHERE audio_url LIKE '%arkleg-state.b-cdn.net%.mp4'
        """
    )
