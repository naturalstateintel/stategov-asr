"""Polymorphic voice_profiles — support non-legislator speakers.

The v1 system identified non-legislator hearing speakers (lobbyists,
witnesses, agency officials) via speaker_pipeline/lobbyist_linker.py.
The v2 UI carried over the "type any name" affordance but the v2 schema
keyed `voice_profiles` on `legislator_id` (PK), so the backend's /correct
endpoint had no way to store anything but a state legislator. This
migration restores parity.

Changes
-------
1. New `external_speakers` table — media-module-owned identities for
   non-legislator speakers (lobbyists, witnesses, citizens, agency
   directors). Carries `display_name`, a normalized lookup key, and
   optional notes. Pre-tracking the upgrade path to platform's
   `entities` table: add an `entity_id` FK later when platform
   populates entities; until then, external_speakers is the source of
   truth.

2. `voice_profiles` becomes polymorphic:
   - new surrogate PK `id UUID`
   - `speaker_kind` enum: 'legislator' | 'external'
   - `legislator_id` (now nullable) — set when speaker_kind='legislator'
   - `external_speaker_id` (nullable FK) — set when speaker_kind='external'
   - CHECK constraint enforces exactly one is set, matching kind
   - partial UNIQUE indexes prevent duplicate profiles per identity

3. `voice_enrollment_clips` re-keys on `voice_profile_id` (FK to
   voice_profiles.id) instead of denormalizing legislator_id. Cleaner;
   cascades correctly when a profile is deleted via rollback_enrollment.

Backfill
--------
The 46 existing voice_profiles rows are all legislator-keyed. We:
  - assign each a fresh UUID PK (`gen_random_uuid()`)
  - set speaker_kind='legislator'
  - leave existing legislator_id values intact
For voice_enrollment_clips (currently 0+ rows post-confirm-loop fix):
  - voice_profile_id is set via the legislator_id → voice_profiles.id join

Revision ID: 0006_polymorphic_voice_profiles
Revises: 0005_review_queue_embeddings
Create Date: 2026-05-21

"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision: str = "0006_polymorphic_voice_profiles"
down_revision: str | None = "0005_review_queue_embeddings"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # ---- 1. external_speakers ------------------------------------------------
    op.create_table(
        "external_speakers",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("display_name", sa.Text(), nullable=False),
        # normalized for dedup: lowercased, trimmed, single-spaced
        sa.Column("display_name_normalized", sa.Text(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("created_by", sa.String(128), nullable=True),
        # Upgrade path: when platform's entities table is populated, set this
        # to the matching entity UUID so downstream consumers can join.
        sa.Column("entity_id", UUID(as_uuid=True), nullable=True),
        sa.UniqueConstraint(
            "display_name_normalized",
            name="external_speakers_normalized_uq",
        ),
    )
    op.create_index(
        "external_speakers_display_name_idx",
        "external_speakers",
        ["display_name"],
    )

    # ---- 2. voice_profiles polymorphic --------------------------------------
    # Add new surrogate id column. Default lets it backfill existing rows.
    op.execute(
        "ALTER TABLE voice_profiles "
        "ADD COLUMN id UUID NOT NULL DEFAULT gen_random_uuid()"
    )
    # speaker_kind discriminator
    op.execute(
        "ALTER TABLE voice_profiles "
        "ADD COLUMN speaker_kind TEXT NOT NULL DEFAULT 'legislator'"
    )
    op.execute(
        "ALTER TABLE voice_profiles "
        "ADD CONSTRAINT voice_profiles_speaker_kind_check "
        "CHECK (speaker_kind IN ('legislator', 'external'))"
    )
    # external_speaker_id FK
    op.add_column(
        "voice_profiles",
        sa.Column(
            "external_speaker_id",
            UUID(as_uuid=True),
            sa.ForeignKey("external_speakers.id", ondelete="RESTRICT"),
            nullable=True,
        ),
    )
    # Swap PK from legislator_id to id BEFORE dropping NOT NULL — pg refuses
    # to drop NOT NULL on a column that's still part of the primary key.
    op.execute("ALTER TABLE voice_profiles DROP CONSTRAINT voice_profiles_pkey")
    op.execute("ALTER TABLE voice_profiles ADD PRIMARY KEY (id)")
    # Now the column is just a regular column — safe to allow nulls so
    # external-speaker rows can leave it empty.
    op.execute("ALTER TABLE voice_profiles ALTER COLUMN legislator_id DROP NOT NULL")
    # Exactly-one-set: speaker_kind matches the populated FK column
    op.execute(
        "ALTER TABLE voice_profiles "
        "ADD CONSTRAINT voice_profiles_identity_check CHECK ( "
        "  (speaker_kind = 'legislator' AND legislator_id IS NOT NULL AND external_speaker_id IS NULL) "
        "  OR "
        "  (speaker_kind = 'external' AND external_speaker_id IS NOT NULL AND legislator_id IS NULL) "
        ")"
    )
    # Partial uniques: one profile per identity
    op.create_index(
        "voice_profiles_legislator_uq",
        "voice_profiles",
        ["legislator_id"],
        unique=True,
        postgresql_where=sa.text("legislator_id IS NOT NULL"),
    )
    op.create_index(
        "voice_profiles_external_uq",
        "voice_profiles",
        ["external_speaker_id"],
        unique=True,
        postgresql_where=sa.text("external_speaker_id IS NOT NULL"),
    )

    # ---- 3. voice_enrollment_clips re-key ----------------------------------
    # Add new FK pointing to voice_profiles.id. Backfill from the legislator
    # join; existing clips are all legislator-keyed.
    op.add_column(
        "voice_enrollment_clips",
        sa.Column("voice_profile_id", UUID(as_uuid=True), nullable=True),
    )
    op.execute(
        "UPDATE voice_enrollment_clips vec "
        "SET voice_profile_id = vp.id "
        "FROM voice_profiles vp "
        "WHERE vec.legislator_id = vp.legislator_id"
    )
    op.execute(
        "ALTER TABLE voice_enrollment_clips "
        "ALTER COLUMN voice_profile_id SET NOT NULL"
    )
    op.create_foreign_key(
        "voice_enrollment_clips_profile_fk",
        "voice_enrollment_clips",
        "voice_profiles",
        ["voice_profile_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index(
        "voice_enrollment_clips_profile_idx",
        "voice_enrollment_clips",
        ["voice_profile_id"],
    )
    # Drop the old denormalized column + its index. Application code that
    # touched it is updated in this revision's companion code change.
    op.drop_index(
        "voice_enrollment_clips_legislator_idx",
        table_name="voice_enrollment_clips",
    )
    op.drop_column("voice_enrollment_clips", "legislator_id")


def downgrade() -> None:
    # Restoring legislator_id on enrollment clips is lossy if any external
    # profiles exist. Refuse the downgrade in that case.
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM voice_profiles WHERE speaker_kind = 'external') THEN "
        "  RAISE EXCEPTION 'Cannot downgrade — external voice_profiles exist'; "
        "END IF; END $$;"
    )

    op.add_column(
        "voice_enrollment_clips",
        sa.Column("legislator_id", UUID(as_uuid=True), nullable=True),
    )
    op.execute(
        "UPDATE voice_enrollment_clips vec "
        "SET legislator_id = vp.legislator_id "
        "FROM voice_profiles vp "
        "WHERE vec.voice_profile_id = vp.id"
    )
    op.execute(
        "ALTER TABLE voice_enrollment_clips "
        "ALTER COLUMN legislator_id SET NOT NULL"
    )
    op.create_index(
        "voice_enrollment_clips_legislator_idx",
        "voice_enrollment_clips",
        ["legislator_id"],
    )
    op.drop_constraint(
        "voice_enrollment_clips_profile_fk",
        "voice_enrollment_clips",
        type_="foreignkey",
    )
    op.drop_index(
        "voice_enrollment_clips_profile_idx",
        table_name="voice_enrollment_clips",
    )
    op.drop_column("voice_enrollment_clips", "voice_profile_id")

    op.drop_index("voice_profiles_external_uq", table_name="voice_profiles")
    op.drop_index("voice_profiles_legislator_uq", table_name="voice_profiles")
    op.execute(
        "ALTER TABLE voice_profiles DROP CONSTRAINT voice_profiles_identity_check"
    )
    op.execute("ALTER TABLE voice_profiles DROP CONSTRAINT voice_profiles_pkey")
    op.execute("ALTER TABLE voice_profiles ADD PRIMARY KEY (legislator_id)")
    op.drop_column("voice_profiles", "external_speaker_id")
    op.execute(
        "ALTER TABLE voice_profiles DROP CONSTRAINT voice_profiles_speaker_kind_check"
    )
    op.drop_column("voice_profiles", "speaker_kind")
    op.drop_column("voice_profiles", "id")
    op.execute("ALTER TABLE voice_profiles ALTER COLUMN legislator_id SET NOT NULL")

    op.drop_index(
        "external_speakers_display_name_idx", table_name="external_speakers"
    )
    op.drop_table("external_speakers")
