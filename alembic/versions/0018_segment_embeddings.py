"""segment_embeddings — pgvector index over transcript segments.

Semantic omni-search phase 1 (specs/omni-semantic-search.md), transcript
half. Vectors are produced by the Samson GPU indexer (pull via
GET /internal/embeddings/pending, push via POST /internal/embeddings —
same internal-token gate as the VPS worker). Segment text itself stays in
transcript_segments; this table joins on (hearing_id, segment_idx=idx).

Raw SQL DDL, no ORM model: the media DB tests build schema from ORM
metadata against plain Postgres, and this table must not force pgvector on
them. All reads/writes go through explicit CAST(:param AS vector) SQL in
semsearch/ + the two endpoint modules.

NOTE deploy: media migrations are applied MANUALLY on Railway
(`railway run -s platform-media-api-web -- alembic upgrade head` from
modules/media) — the Dockerfile CMD deliberately skips alembic.

Revision ID: 0018_segment_embeddings
Revises: 0017_hearing_summary
Create Date: 2026-07-06
"""
from __future__ import annotations

from alembic import op

revision: str = "0018_segment_embeddings"
down_revision: str | None = "0017_hearing_summary"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE segment_embeddings (
            id BIGSERIAL PRIMARY KEY,
            hearing_id UUID NOT NULL
                REFERENCES hearings(id) ON DELETE CASCADE,
            -- transcript_segments.idx (exposed as segment_idx in the API)
            segment_idx INTEGER NOT NULL,
            -- sha256 of the exact (truncated) text embedded — re-embed
            -- trigger for corrected transcripts.
            content_sha256 VARCHAR(64) NOT NULL,
            model VARCHAR(64) NOT NULL,
            embedding vector(1024) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_segment_embeddings_key
                UNIQUE (hearing_id, segment_idx, model)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_segment_embeddings_hearing "
        "ON segment_embeddings (hearing_id)"
    )
    op.execute(
        "CREATE INDEX ix_segment_embeddings_hnsw ON segment_embeddings "
        "USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE segment_embeddings")
