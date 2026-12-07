"""Query-time embedding client — mirrors the platform copy exactly (see
apps/platform-api/src/legtrack_platform/semsearch/client.py). Raises
EmbedUnavailableError on any failure; the search endpoint maps that to 503
so the app degrades to keyword search."""

from __future__ import annotations

import math

import httpx

from ..config import get_settings
from .spec import EMBED_DIMS, query_prefix


class EmbedUnavailableError(RuntimeError):
    """Embed endpoint unconfigured, unreachable, or returned garbage."""


async def embed_query(text: str) -> list[float]:
    settings = get_settings()
    if not settings.embed_endpoint_url or not settings.embed_endpoint_token:
        raise EmbedUnavailableError("embed endpoint not configured")
    model = settings.embed_model
    payload = {"model": model, "input": [query_prefix(model) + text]}
    try:
        async with httpx.AsyncClient(
            timeout=settings.embed_query_timeout_s
        ) as client:
            resp = await client.post(
                f"{settings.embed_endpoint_url.rstrip('/')}/api/embed",
                json=payload,
                headers={
                    "Authorization": f"Bearer {settings.embed_endpoint_token}"
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise EmbedUnavailableError(f"embed endpoint failed: {exc}") from exc

    embeddings = data.get("embeddings")
    if (
        not isinstance(embeddings, list)
        or len(embeddings) != 1
        or not isinstance(embeddings[0], list)
        or len(embeddings[0]) != EMBED_DIMS
        or not all(
            isinstance(x, (int, float)) and math.isfinite(x)
            for x in embeddings[0]
        )
    ):
        raise EmbedUnavailableError("embed endpoint returned a malformed vector")
    return [float(x) for x in embeddings[0]]
