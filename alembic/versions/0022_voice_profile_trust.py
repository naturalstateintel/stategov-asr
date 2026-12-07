"""voice_profiles: record whether a profile is trustworthy, and quarantine bad ones

An 18-hearing validation found that voice auto-attribution writes wrong names at
roughly 1 in 4 (6 wrong of 27 auto-assignments), and that some profiles are simply
not the person they claim to be: three of the 27 that could be checked against
their own namesake's human-labelled speech in another hearing scored +0.042,
+0.143 and +0.282, against a genuine cross-session level of about +0.75. One of
them (Dwight Tosh) then matched a real cluster at 0.910, comfortably above the
0.82 auto-attribute bar, and wrote a wrong name.

Similarity alone cannot detect this: a profile built from the wrong diarization
cluster is internally coherent AND wrong. The only thing that catches it is an
independent comparison against that person's speech elsewhere. These columns store
the result of that check so the matcher can refuse to use an unverified or
quarantined profile.

  identity_verified_at / identity_verified_sim
      set by scripts/verify_profiles.py when the profile agreed with its own
      namesake's independently-labelled speech from a DIFFERENT hearing.
  quarantined_at / quarantine_reason
      set when it disagreed. A quarantined profile is excluded from matching but
      is NOT deleted: its clips are the evidence for the diagnosis, and deleting
      them would make the decision unreviewable.

Revision ID: 0022_voice_profile_trust
Revises: 0021_hearing_superseded
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0022_voice_profile_trust"
down_revision: str | None = "0021_hearing_superseded"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "voice_profiles",
        sa.Column("identity_verified_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "voice_profiles",
        sa.Column("identity_verified_sim", sa.Float(), nullable=True),
    )
    op.add_column(
        "voice_profiles",
        sa.Column("quarantined_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "voice_profiles",
        sa.Column("quarantine_reason", sa.Text(), nullable=True),
    )
    # The matcher's hot path filters on this, and quarantined profiles are rare.
    op.create_index(
        "voice_profiles_quarantined_idx",
        "voice_profiles",
        ["quarantined_at"],
        postgresql_where=sa.text("quarantined_at IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("voice_profiles_quarantined_idx", table_name="voice_profiles")
    op.drop_column("voice_profiles", "quarantine_reason")
    op.drop_column("voice_profiles", "quarantined_at")
    op.drop_column("voice_profiles", "identity_verified_sim")
    op.drop_column("voice_profiles", "identity_verified_at")
