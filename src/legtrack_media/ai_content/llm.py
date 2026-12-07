"""One OpenRouter chat call that reports what it cost.

The transcript goes first as its own content block marked cacheable, so the
moments call and the recap call for the same hearing share one cached prompt
prefix (Anthropic prompt caching through OpenRouter). The cost comes from
OpenRouter's `usage.cost`; when it is missing, it is priced from the model's
list price so the ledger never under-counts.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

# USD per million tokens (input, output). Used for the pre-call estimate and
# when OpenRouter omits usage.cost. Unknown models price at the top line so an
# estimate errs high.
PRICES: dict[str, tuple[float, float]] = {
    "anthropic/claude-sonnet-5.5": (2.0, 10.0),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-opus-5.5": (4.0, 20.0),
}
UNKNOWN_PRICE = (5.0, 25.0)
CHARS_PER_TOKEN = 3.5


@dataclass
class Completion:
    text: str
    model: str
    cost_usd: float
    prompt_tokens: int | None
    completion_tokens: int | None


Complete = Callable[[str, str, str, int], Awaitable[Completion]]


def price_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = PRICES.get(model, UNKNOWN_PRICE)
    return (prompt_tokens * pin + completion_tokens * pout) / 1_000_000


def estimate_usd(model: str, prompt_chars: int, max_tokens: int) -> float:
    """Upper-bound estimate before a call: the whole prompt uncached and the
    full output allowance."""
    return price_usd(model, int(prompt_chars / CHARS_PER_TOKEN), max_tokens)


def openrouter_complete(api_key: str, base_url: str) -> Complete:
    async def complete(model: str, transcript: str, instruction: str, max_tokens: int) -> Completion:
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "usage": {"include": True},
            "provider": {"data_collection": "deny"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": transcript, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": instruction},
                    ],
                }
            ],
        }
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {api_key}"},
            )
        resp.raise_for_status()
        data = resp.json()
        if data.get("error"):
            raise RuntimeError(f"openrouter error: {data['error']}")
        usage = data.get("usage") or {}
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        cost = usage.get("cost")
        if not isinstance(cost, (int, float)):
            cost = price_usd(model, pt or 0, ct or 0)
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return Completion(text=text, model=model, cost_usd=float(cost), prompt_tokens=pt, completion_tokens=ct)

    return complete
