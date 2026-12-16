"""AssemblyAI transcription client + segment normalization.

Async, URL-based submission (no local audio upload — AssemblyAI fetches
from the Bunny URL). Used by the worker when a hearing's
ingest_status=downloaded and no transcript_id is set yet.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

ASSEMBLYAI_BASE = "https://api.assemblyai.com/v2"

# Default batch ASR speech model (2026-12-15 cloud benchmark: Universal-3 Pro
# unlocks 1,000 keyterms, 98.9% proper-noun recall, and -12.5pp turn merges).
# Universal-2 caps TOTAL prompted words at 200; both models cap each phrase at
# six words and 50 characters. Keep MAX_WORD_BOOST for the Universal-2 rollback
# budget and existing worker call boundaries.
DEFAULT_SPEECH_MODEL = "universal-3-pro"
MAX_WORD_BOOST = 200
MAX_CONTEXT_KEYTERMS = 1000
MAX_KEYTERM_CHARS = 50

# Standard Arkansas committee-procedure phrases the ASR routinely mishears
# ("do you recognize her" for "you're recognized, sir"). Boosting them nudges
# the model toward the real wording at the SOURCE — we never post-edit the cited
# transcript. Names are added per hearing on top of these (build_word_boost).
HEARING_PROCEDURE_PHRASES: tuple[str, ...] = (
    "the chair recognizes",
    "the chair recognizes the gentleman",
    "the chair recognizes the gentlelady",
    "the chair recognizes the senator",
    "the chair recognizes the representative",
    "you're recognized",
    "is recognized",
    "Mr. Chairman",
    "Madam Chair",
    "Mister Chair",
    "Madam Chairman",
    "without objection",
    "point of order",
    "point of information",
    "roll call",
    "do pass",
    "do pass as amended",
    "the gentleman yields",
    "the gentlelady yields",
    "all those in favor",
    "all opposed",
    "the motion carries",
    "the ayes have it",
    "I move that",
    "I second",
    "the bill is before the committee",
    "Arkansas General Assembly",
    "Arkansas Legislative Council",
    "Bureau of Legislative Research",
)


def build_word_boost(
    legislator_names: list[str] | None = None,
    *,
    phrases: tuple[str, ...] = HEARING_PROCEDURE_PHRASES,
    limit: int = MAX_WORD_BOOST,
) -> list[str]:
    """Assemble an AssemblyAI custom-vocabulary list for a hearing.

    Procedure phrases first (always relevant), then each legislator's full name
    and bare last name (the tokens the ASR garbles). Deduped case-insensitively,
    order-preserving, capped at ``limit``. Pure + unit-tested; the worker fetches
    the roster and the result is passed to ``submit(word_boost=...)``.
    """
    out: list[str] = []
    seen: set[str] = set()

    def add(term: str | None) -> None:
        if not term:
            return
        t = " ".join(term.split())
        if len(t) < 2:
            return
        key = t.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(t)

    for p in phrases:
        add(p)
    # With a jurisdiction-wide fallback roster, surnames cover more people
    # within the provider's total-word budget. Committee rosters usually fit
    # both surnames and full names. These are vocabulary, never identity labels.
    for name in legislator_names or []:
        parts = name.split()
        if parts:
            add(parts[-1])
    for name in legislator_names or []:
        add(name)
    return out[:limit]


class AssemblyAIError(RuntimeError):
    pass


# Account-level refusal causes. Each is also the token the worker logs once per
# cool-off window, so an operator can grep for it.
BILLING_BLOCKED = "ASSEMBLYAI_BILLING_BLOCKED"
AUTH_BLOCKED = "ASSEMBLYAI_AUTH_BLOCKED"
QUOTA_BLOCKED = "ASSEMBLYAI_QUOTA_BLOCKED"


class AssemblyAIBlockedError(AssemblyAIError):
    """AssemblyAI refused the ACCOUNT (billing, auth or quota), not the hearing.

    The job never ran, so the hearing is not at fault and must not be marked
    failed: the worker leaves it in `downloaded` and pauses new submissions for
    a cool-off. Subclasses AssemblyAIError so existing handlers still catch it.
    The message carries only a status code and a reason token, never a body.
    """

    def __init__(self, message: str, *, cause: str):
        super().__init__(message)
        self.cause = cause


def classify_account_block(status_code: int | None, detail: str | None) -> str | None:
    """Map a provider refusal to a block cause, or None for a per-job failure.

    ``detail`` is the provider's error text (lower-cased here); it is only
    inspected, never returned. Billing wins over auth over quota because a
    negative balance can arrive as 401/403 on some endpoints.
    """
    d = (detail or "").lower()
    if (
        status_code == 402
        or ("balance" in d and ("negative" in d or "insufficient" in d))
        or "billing" in d
        or "payment" in d
    ):
        return BILLING_BLOCKED
    if status_code in (401, 403) or "api key" in d or "unauthorized" in d:
        return AUTH_BLOCKED
    if status_code == 429 or "quota" in d or "rate limit" in d or "too many requests" in d:
        return QUOTA_BLOCKED
    return None


def _error_detail(r: httpx.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        return ""
    return str(body.get("error", "")).lower() if isinstance(body, dict) else ""


# The header AssemblyAI sends the webhook secret in (api/assemblyai_webhook.py).
WEBHOOK_HEADER = "X-StateGov-Webhook-Secret"


class AssemblyAIClient:
    def __init__(self, api_key: str):
        if not api_key:
            raise AssemblyAIBlockedError("ASSEMBLYAI_API_KEY not set", cause=AUTH_BLOCKED)
        self.api_key = api_key
        self.headers = {"Authorization": api_key}

    async def submit(
        self,
        audio_url: str,
        *,
        speakers_expected: int | None = None,
        word_boost: list[str] | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        speech_model: str = DEFAULT_SPEECH_MODEL,
    ) -> str:
        """Submit a URL transcription job; return AssemblyAI transcript_id.

        ``word_boost`` is the internal custom-vocabulary input. It is sent as
        the current ``keyterms_prompt`` field, never legacy word_boost or
        boost_param. ``speech_model`` defaults to Universal-3 Pro (up to 1,000
        keyterms, 1-6 words and <=50 chars per phrase); passing ``universal-2``
        enforces Universal-2's 200 total-word budget. Empty terms omit prompting
        rather than introducing generic or fabricated vocabulary.

        ``speakers_expected`` defaults to None and is OMITTED from the request.
        AssemblyAI treats it as an instruction, not a hint: it returns exactly
        that many clusters regardless of how many people are in the room. The
        old default of 20 shattered every hearing into 20 voice clusters -- two
        hearings with 3 real speakers each came back as 20 and 20. Omitting it
        lets diarization infer the count: the same two hearings return 2 and 3,
        and across four hearings we measured ~1.0 clusters per person at
        95.6-99.7% cluster purity. Pass an int only for audio where the count is
        genuinely known.
        """
        model = (speech_model or DEFAULT_SPEECH_MODEL).strip() or DEFAULT_SPEECH_MODEL
        payload: dict[str, Any] = {
            "audio_url": audio_url,
            # Pin the requested speech model explicitly so provider defaults
            # never silently change our tier or keyterm limits.
            "speech_models": [model],
            "speaker_labels": True,
            "language_code": "en_us",
            "punctuate": True,
            "format_text": True,
        }
        if speakers_expected is not None:
            payload["speakers_expected"] = speakers_expected
        # Completion webhook: only an https URL, and only with its secret, so a
        # caller can always verify a POST really came from this job.
        if webhook_url and webhook_secret and webhook_url.startswith("https://"):
            payload["webhook_url"] = webhook_url
            payload["webhook_auth_header_name"] = WEBHOOK_HEADER
            payload["webhook_auth_header_value"] = webhook_secret
        if word_boost:
            keyterms: list[str] = []
            seen: set[str] = set()
            words_used = 0
            word_budget = MAX_WORD_BOOST if model == "universal-2" else None
            for raw in word_boost:
                if len(keyterms) >= MAX_CONTEXT_KEYTERMS:
                    break
                term = " ".join(raw.split())
                words = len(term.split())
                if (
                    not 1 <= words <= 6
                    or len(term) > MAX_KEYTERM_CHARS
                    or term.casefold() in seen
                    or (word_budget is not None and words_used + words > word_budget)
                ):
                    continue
                keyterms.append(term)
                seen.add(term.casefold())
                words_used += words
            if keyterms:
                payload["keyterms_prompt"] = keyterms
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                f"{ASSEMBLYAI_BASE}/transcript",
                json=payload,
                headers=self.headers,
            )
            try:
                r.raise_for_status()
            except httpx.HTTPStatusError:
                # Keep actionable field names, never arbitrary provider bodies,
                # credential echoes or source URLs in stored ingest_error/logs.
                detail = _error_detail(r)
                if "balance" in detail and "negative" in detail:
                    raise AssemblyAIBlockedError(
                        f"submit HTTP {r.status_code}; reason=account_balance_negative",
                        cause=BILLING_BLOCKED,
                    ) from None
                cause = classify_account_block(r.status_code, detail)
                if cause is not None:
                    raise AssemblyAIBlockedError(
                        f"submit HTTP {r.status_code}; reason={cause}", cause=cause
                    ) from None
                fields = [name for name in ("speech_models", "keyterms_prompt", "word_boost", "boost_param",
                          "audio_url", "language_code", "speaker_labels") if name in detail]
                raise AssemblyAIError(
                    f"submit HTTP {r.status_code}; fields={','.join(fields) or 'unspecified'}"
                ) from None
            tid = r.json().get("id")
            if not tid:
                raise AssemblyAIError("submit returned no transcript id")
            logger.info(
                "AssemblyAI submitted: %s (model=%s, keyterms=%d)",
                tid,
                model,
                len(payload.get("keyterms_prompt") or []),
            )
            return tid

    async def fetch(self, transcript_id: str) -> dict[str, Any]:
        """Fetch transcript state (status: queued|processing|completed|error).

        Account-level refusals raise AssemblyAIBlockedError; any other HTTP
        failure raises httpx.HTTPStatusError as before (404 = job unknown).
        """
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                f"{ASSEMBLYAI_BASE}/transcript/{transcript_id}",
                headers=self.headers,
            )
            if r.is_error:
                cause = classify_account_block(r.status_code, _error_detail(r))
                if cause is not None:
                    raise AssemblyAIBlockedError(
                        f"poll HTTP {r.status_code}; reason={cause}", cause=cause
                    )
            r.raise_for_status()
            return r.json()


def _utterance_words(utt: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Compact per-word timing from an AssemblyAI utterance.

    AssemblyAI returns word-level timing for free in ``utterance.words``
    ([{text, start (ms), end (ms), confidence, speaker}]); we previously
    discarded it. Persisting it lets the sub-segment split snap to a real word
    boundary instead of interpolating from a character offset. Keep only what
    the split needs (text + ms bounds + confidence); the per-word speaker is
    redundant with the parent segment's diarization label. None when empty.
    """
    out: list[dict[str, Any]] = []
    for w in utt.get("words") or []:
        wt = (w.get("text") or "").strip()
        if not wt:
            continue
        out.append(
            {
                "text": wt,
                "start_ms": int(w.get("start") or 0),
                "end_ms": int(w.get("end") or 0),
                "confidence": w.get("confidence"),
            }
        )
    return out or None


def utterances_to_segments(utterances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map AssemblyAI utterances → transcript_segments rows.

    AssemblyAI utterances:
        {text, start (ms), end (ms), speaker (label), confidence, words[], ...}

    The keys here are spread straight into the bulk insert (worker.py), so they
    must match transcript_segments columns. ``confidence`` (the utterance's ASR
    transcription confidence) and ``words`` (per-word timing) are now CAPTURED
    rather than dropped: both ride for free on a job we already pay for, and
    both feed downstream work (confidence → review-queue triage; words →
    word-boundary sub-segment splitting). ``words`` is None when AssemblyAI
    returned no word list.
    """
    segments = []
    for idx, utt in enumerate(utterances or []):
        text = (utt.get("text") or "").strip()
        if not text:
            continue
        confidence = utt.get("confidence")
        segments.append(
            {
                "idx": idx,
                "start_ms": int(utt.get("start") or 0),
                "end_ms": int(utt.get("end") or 0),
                "text": text,
                "diarization_label": utt.get("speaker"),
                "legislator_id": None,
                "confidence": float(confidence) if confidence is not None else None,
                "source_method": "unknown",
                "words": _utterance_words(utt),
            }
        )
    return segments
