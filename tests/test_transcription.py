"""utterances_to_segments — capture AssemblyAI confidence + word timing.

Pure normalization, no DB. Guards the Phase-0 fix that stops discarding the
per-utterance confidence and per-word timestamps AssemblyAI already returns.
"""

from __future__ import annotations

import asyncio

import pytest

from legtrack_media import transcription
from legtrack_media.transcription import (
    HEARING_PROCEDURE_PHRASES,
    AssemblyAIClient,
    _utterance_words,
    build_word_boost,
    utterances_to_segments,
)


def _utt(text="hello there", start=1000, end=2000, speaker="A", confidence=0.91, words=None):
    u = {"text": text, "start": start, "end": end, "speaker": speaker}
    if confidence is not None:
        u["confidence"] = confidence
    if words is not None:
        u["words"] = words
    return u


def test_confidence_is_captured_not_dropped():
    segs = utterances_to_segments([_utt(confidence=0.91)])
    assert len(segs) == 1
    assert segs[0]["confidence"] == 0.91
    assert isinstance(segs[0]["confidence"], float)


def test_confidence_none_when_absent():
    segs = utterances_to_segments([_utt(confidence=None)])
    assert segs[0]["confidence"] is None


def test_word_timing_captured_and_normalized():
    words = [
        {"text": "hello", "start": 1000, "end": 1400, "confidence": 0.99, "speaker": "A"},
        {"text": "there", "start": 1450, "end": 2000, "confidence": 0.88, "speaker": "A"},
    ]
    segs = utterances_to_segments([_utt(words=words)])
    out = segs[0]["words"]
    assert out == [
        {"text": "hello", "start_ms": 1000, "end_ms": 1400, "confidence": 0.99},
        {"text": "there", "start_ms": 1450, "end_ms": 2000, "confidence": 0.88},
    ]


def test_words_none_when_absent_or_empty():
    assert utterances_to_segments([_utt(words=None)])[0]["words"] is None
    assert utterances_to_segments([_utt(words=[])])[0]["words"] is None
    # blank/whitespace word text is filtered out → None when nothing survives
    assert _utterance_words({"words": [{"text": "  ", "start": 0, "end": 1}]}) is None


def test_empty_text_utterance_skipped():
    segs = utterances_to_segments([_utt(text="   "), _utt(text="real")])
    assert [s["text"] for s in segs] == ["real"]


def test_segment_shape_matches_columns():
    segs = utterances_to_segments([_utt()])
    # Keys are spread straight into the transcript_segments bulk insert, so the
    # shape must stay aligned with the model columns.
    assert set(segs[0]) == {
        "idx", "start_ms", "end_ms", "text", "diarization_label",
        "legislator_id", "confidence", "source_method", "words",
    }
    assert segs[0]["diarization_label"] == "A"
    assert segs[0]["source_method"] == "unknown"
    assert segs[0]["legislator_id"] is None


# --- build_word_boost (AssemblyAI custom vocabulary) ------------------------


def test_word_boost_includes_phrases_and_names():
    wb = build_word_boost(["Clarke Tucker", "Joshua Bryant"])
    # The procedure phrases that target the misheard wording are present.
    assert "the chair recognizes" in wb
    assert "you're recognized" in wb
    # Full names AND bare last names (the tokens the ASR garbles).
    assert "Clarke Tucker" in wb
    assert "Tucker" in wb
    assert "Bryant" in wb


def test_word_boost_dedupes_case_insensitively():
    wb = build_word_boost(["Clarke Tucker", "clarke tucker", "Andy Tucker"])
    lowered = [t.lower() for t in wb]
    assert lowered.count("clarke tucker") == 1
    assert lowered.count("tucker") == 1  # shared last name added once


def test_word_boost_respects_limit():
    names = [f"First{i} Last{i}" for i in range(2000)]
    wb = build_word_boost(names, limit=50)
    assert len(wb) == 50


def test_word_boost_empty_names_is_just_phrases():
    wb = build_word_boost([])
    assert wb == list(HEARING_PROCEDURE_PHRASES)


# --- submit payload: speakers_expected must stay OFF the request -------------


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return {"id": "fake-transcript-id"}


class _CapturingClient:
    """Stands in for httpx.AsyncClient and records the POSTed JSON body."""

    captured: dict | None = None

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None, headers=None):
        _CapturingClient.captured = json
        return _FakeResponse(json)


def _submit_payload(monkeypatch, **kwargs):
    monkeypatch.setattr(transcription.httpx, "AsyncClient", _CapturingClient)
    _CapturingClient.captured = None
    client = AssemblyAIClient("test-key")
    asyncio.run(client.submit("https://example.invalid/a.mp3", **kwargs))
    return _CapturingClient.captured


def test_submit_omits_speakers_expected_by_default(monkeypatch):
    # A hardcoded speakers_expected is an INSTRUCTION to AssemblyAI, not a hint:
    # it returned exactly 20 clusters for 3-speaker hearings. Omitting the key
    # lets diarization infer the real count. Regression guard, not a style test.
    payload = _submit_payload(monkeypatch)
    assert "speakers_expected" not in payload
    assert payload["speaker_labels"] is True


def test_submit_includes_speakers_expected_when_explicitly_given(monkeypatch):
    payload = _submit_payload(monkeypatch, speakers_expected=3)
    assert payload["speakers_expected"] == 3


def test_submit_defaults_to_universal_3_pro_and_allows_universal_2_rollback(monkeypatch):
    payload = _submit_payload(monkeypatch)
    assert payload['speech_models'] == ['universal-3-pro']
    rollback = _submit_payload(monkeypatch, speech_model='universal-2')
    assert rollback['speech_models'] == ['universal-2']


def test_submit_failure_does_not_expose_provider_body(monkeypatch):
    import httpx
    import pytest

    from legtrack_media.transcription import AssemblyAIError

    async def bad_post(self, url, json=None, headers=None):
        return httpx.Response(400, request=httpx.Request('POST',url),
            json={'error':'speech_models required; private-value https://example.invalid/private'})
    monkeypatch.setattr(_CapturingClient, 'post', bad_post)
    monkeypatch.setattr(transcription.httpx, 'AsyncClient', _CapturingClient)
    with pytest.raises(AssemblyAIError) as error:
        asyncio.run(AssemblyAIClient('private-key').submit('https://example.invalid/private'))
    assert str(error.value) == 'submit HTTP 400; fields=speech_models'
    assert 'private' not in str(error.value)


def test_submit_missing_id_never_copies_raw_body(monkeypatch):
    import httpx
    import pytest

    from legtrack_media.transcription import AssemblyAIError

    async def bad_post(self, url, json=None, headers=None):
        return httpx.Response(200, request=httpx.Request('POST',url), json={'secret':'private-value'})
    monkeypatch.setattr(_CapturingClient, 'post', bad_post)
    monkeypatch.setattr(transcription.httpx, 'AsyncClient', _CapturingClient)
    with pytest.raises(AssemblyAIError, match='submit returned no transcript id'):
        asyncio.run(AssemblyAIClient('private-key').submit('https://example.invalid/private'))


def test_submit_uses_current_bounded_keyterms_contract(monkeypatch):
    too_long = 'A' * 51
    terms = ['   Clarke   Tucker  ', '', 'one two three four five six seven', too_long, 'Clarke Tucker']
    terms += [f'Example term {n}' for n in range(1100)]
    payload = _submit_payload(monkeypatch, word_boost=terms)
    assert 'word_boost' not in payload and 'boost_param' not in payload
    assert len(payload['keyterms_prompt']) == 1000
    assert payload['keyterms_prompt'][0] == 'Clarke Tucker'
    assert too_long not in payload['keyterms_prompt']
    assert all(1 <= len(term.split()) <= 6 and len(term) <= 50 for term in payload['keyterms_prompt'])


def test_submit_empty_keyterms_omitted(monkeypatch):
    payload = _submit_payload(monkeypatch, word_boost=['', 'one two three four five six seven', 'X' * 55])
    assert 'keyterms_prompt' not in payload


def test_submit_funding_failure_is_actionable_without_body_leak(monkeypatch):
    import httpx
    import pytest

    from legtrack_media.transcription import AssemblyAIError

    async def bad_post(self, url, json=None, headers=None):
        return httpx.Response(400, request=httpx.Request('POST',url),
                             json={'error':'Your current account balance is negative. private-value'})
    monkeypatch.setattr(_CapturingClient, 'post', bad_post)
    monkeypatch.setattr(transcription.httpx, 'AsyncClient', _CapturingClient)
    with pytest.raises(AssemblyAIError) as error:
        asyncio.run(AssemblyAIClient('private-key').submit('https://example.invalid/private'))
    assert str(error.value) == 'submit HTTP 400; reason=account_balance_negative'


def test_submit_universal_2_enforces_200_word_budget(monkeypatch):
    terms = [f'Firstname Lastname{n}' for n in range(200)]
    payload = _submit_payload(monkeypatch, word_boost=terms, speech_model='universal-2')
    assert len(payload['keyterms_prompt']) == 100
    assert sum(len(term.split()) for term in payload['keyterms_prompt']) == 200
    assert all(term in terms for term in payload['keyterms_prompt'])


def test_submit_universal_3_pro_accepts_more_than_200_words(monkeypatch):
    terms = [f'Firstname Lastname{n}' for n in range(300)]
    payload = _submit_payload(monkeypatch, word_boost=terms, speech_model='universal-3-pro')
    assert len(payload['keyterms_prompt']) == 300
    assert sum(len(term.split()) for term in payload['keyterms_prompt']) == 600


# --- account-level refusals are transient, never per-hearing failures --------


def test_classify_account_block():
    from legtrack_media.transcription import (
        AUTH_BLOCKED,
        BILLING_BLOCKED,
        QUOTA_BLOCKED,
        classify_account_block,
    )

    assert classify_account_block(400, "your current account balance is negative") == BILLING_BLOCKED
    assert classify_account_block(402, "") == BILLING_BLOCKED
    assert classify_account_block(None, "Please update your Billing details") == BILLING_BLOCKED
    assert classify_account_block(401, "authentication error") == AUTH_BLOCKED
    assert classify_account_block(403, "") == AUTH_BLOCKED
    assert classify_account_block(429, "") == QUOTA_BLOCKED
    assert classify_account_block(None, "concurrency quota exceeded") == QUOTA_BLOCKED
    # Per-job problems stay per-job.
    assert classify_account_block(400, "speech_models required") is None
    assert classify_account_block(None, "Transcoding failed") is None
    assert classify_account_block(None, None) is None


def _refusing_post(status, body):
    import httpx

    async def bad_post(self, url, json=None, headers=None):
        return httpx.Response(status, request=httpx.Request('POST', url), json=body)
    return bad_post


@pytest.mark.parametrize(
    "status, body, cause",
    [
        (400, {'error': 'Your current account balance is negative. private-value'},
         'ASSEMBLYAI_BILLING_BLOCKED'),
        (401, {'error': 'Invalid API key private-value'}, 'ASSEMBLYAI_AUTH_BLOCKED'),
        (429, {'error': 'Too many requests private-value'}, 'ASSEMBLYAI_QUOTA_BLOCKED'),
    ],
)
def test_submit_account_refusal_raises_blocked_without_leaks(monkeypatch, status, body, cause):
    from legtrack_media.transcription import AssemblyAIBlockedError

    monkeypatch.setattr(_CapturingClient, 'post', _refusing_post(status, body))
    monkeypatch.setattr(transcription.httpx, 'AsyncClient', _CapturingClient)
    with pytest.raises(AssemblyAIBlockedError) as error:
        asyncio.run(AssemblyAIClient('private-key').submit('https://example.invalid/private'))
    assert error.value.cause == cause
    assert 'private' not in str(error.value)


def test_missing_key_is_auth_block():
    from legtrack_media.transcription import AssemblyAIBlockedError

    with pytest.raises(AssemblyAIBlockedError) as error:
        AssemblyAIClient('')
    assert error.value.cause == 'ASSEMBLYAI_AUTH_BLOCKED'


class _GetClient(_CapturingClient):
    response: tuple = (200, {})

    async def get(self, url, headers=None):
        import httpx

        status, body = _GetClient.response
        return httpx.Response(status, request=httpx.Request('GET', url), json=body)


def test_fetch_auth_refusal_raises_blocked(monkeypatch):
    from legtrack_media.transcription import AssemblyAIBlockedError

    monkeypatch.setattr(_GetClient, 'response', (401, {'error': 'Invalid API key private-value'}))
    monkeypatch.setattr(transcription.httpx, 'AsyncClient', _GetClient)
    with pytest.raises(AssemblyAIBlockedError) as error:
        asyncio.run(AssemblyAIClient('private-key').fetch('tid'))
    assert 'private' not in str(error.value)


def test_fetch_not_found_stays_http_error(monkeypatch):
    import httpx

    monkeypatch.setattr(_GetClient, 'response', (404, {'error': 'Transcript not found'}))
    monkeypatch.setattr(transcription.httpx, 'AsyncClient', _GetClient)
    with pytest.raises(httpx.HTTPStatusError) as error:
        asyncio.run(AssemblyAIClient('private-key').fetch('tid'))
    assert error.value.response.status_code == 404


async def test_context_pack_terms_and_fallback(monkeypatch):
    from unittest.mock import AsyncMock

    import httpx

    from legtrack_media import platform

    get = AsyncMock(return_value=httpx.Response(200, json={"keyterms": [None, " ", "A", "A"] +
                                                            [f"Term{i}" for i in range(1200)]}))
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    assert await platform.get_context_keyterms(None) == []
    get.assert_not_awaited()
    terms = await platform.get_context_keyterms("meeting")
    assert get.await_args.args[0].endswith("/api/hearings/meeting/context-pack")
    assert len(terms) == 1000 and terms[:2] == ["A", "Term0"]
    get.return_value = httpx.Response(404)
    assert await platform.get_context_keyterms("meeting") == []
    get.side_effect = httpx.ReadTimeout("timeout")
    assert await platform.get_context_keyterms("meeting") == []
