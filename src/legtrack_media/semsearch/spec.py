"""Embedding contract for transcript semantic search — MUST stay in lockstep
with apps/platform-api/src/legtrack_platform/semsearch/spec.py and
infrastructure/samson-indexer/indexer.py (query and corpus must use the
same model and the same text transforms). See the platform copy for the
model-choice rationale (2026-07-06 proof).
"""

from __future__ import annotations

import hashlib

EMBED_DIMS = 1024
DEFAULT_EMBED_MODEL = "snowflake-arctic-embed2"

QUERY_PREFIXES: dict[str, str] = {
    "snowflake-arctic-embed2": "query: ",
    "nomic-embed-text": "search_query: ",
}
DOCUMENT_PREFIXES: dict[str, str] = {
    "snowflake-arctic-embed2": "",
    "nomic-embed-text": "search_document: ",
}

# Segments shorter than this aren't embedded — sub-sentence crosstalk ("Thank
# you, Mr. Chair") carries no topical signal and pollutes ranking. Keyword
# search still covers every segment, so nothing becomes unfindable.
MIN_SEGMENT_CHARS = 80

# Longest text ever embedded; segments are truncated to this in BOTH the
# pending SQL (left(text, N)) and the sha computation, or change detection
# would loop forever on long segments.
MAX_DOC_CHARS = 8000


def query_prefix(model: str) -> str:
    return QUERY_PREFIXES.get(model, "")


def document_prefix(model: str) -> str:
    return DOCUMENT_PREFIXES.get(model, "")


def content_sha(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def to_vector_literal(embedding: list[float]) -> str:
    """pgvector text-input form — bound as a string param and CAST in SQL,
    which avoids registering an asyncpg codec for the vector type."""
    return "[" + ",".join(f"{x:.8g}" for x in embedding) + "]"
