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


# --- keyterms filter-before-slice & HTTP 400 degraded submit retry -----------


async def test_context_pack_filters_and_dedups_before_slicing(monkeypatch):
    from unittest.mock import AsyncMock

    import httpx

    from legtrack_media import platform

    # 150 over-length (>50 chars) 1-6 word strings + 100 case/whitespace dupes
    # placed BEFORE valid tail terms must NOT displace valid terms past index 1000.
    overlong = [f"Joint Interim Committee Appropriations Legislation {i:04d}" for i in range(150)]
    assert all(len(s) > 50 and 1 <= len(s.split()) <= 6 for s in overlong)
    exact_50 = "A" * 50
    raw_terms = (
        [None, 123, "", "   ", "one two three four five six seven", "  Clarke   Tucker  ", exact_50]
        + overlong
        + ["clarke tucker", "CLARKE TUCKER"]
        + [f"valid term {i}" for i in range(50)]
        + [f"VALID   TERM   {i}" for i in range(50)]  # case + whitespace dupes
        + [f"TailTerm {i}" for i in range(1050)]
    )

    get = AsyncMock(return_value=httpx.Response(200, json={"keyterms": raw_terms}))
    monkeypatch.setattr(httpx.AsyncClient, "get", get)

    terms = await platform.get_context_keyterms("meeting-123")
    assert len(terms) == 1000
    assert terms[0] == "Clarke Tucker"
    assert terms[1] == exact_50
    assert all(1 <= len(t.split()) <= 6 and len(t) <= 50 for t in terms)
    assert len({t.casefold() for t in terms}) == 1000
    # 1 (Clarke Tucker) + 1 (exact_50) + 50 (valid term 0..49) + 948 (TailTerm 0..947) = 1000
    assert "TailTerm 947" in terms
    assert "TailTerm 948" not in terms


def _install_sequenced_post(monkeypatch, responses):
    """Install a fake httpx.AsyncClient whose POST records every payload copy
    and yields ``responses`` in order."""
    import httpx

    sent: list[dict] = []
    it = iter(responses)

    class _SequencedClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            sent.append(dict(json or {}))
            status, body = next(it)
            return httpx.Response(status, request=httpx.Request("POST", url), json=body)

    monkeypatch.setattr(transcription.httpx, "AsyncClient", _SequencedClient)
    return sent


def test_submit_400_with_keyterms_retries_once_without_keyterms_and_succeeds(monkeypatch, caplog):
    import logging

    api_key = "sk-super-secret-api-key"
    webhook_secret = "whsec-super-secret"
    sent = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": f"Invalid keyterms_prompt token near {api_key} and {webhook_secret}"}),
            (200, {"id": "tid-no-keyterms"}),
        ],
    )
    client = AssemblyAIClient(api_key)
    with caplog.at_level(logging.WARNING, logger="legtrack_media.transcription"):
        tid = asyncio.run(
            client.submit(
                "https://cdn.example/hearing.mp3",
                word_boost=["Clarke Tucker", "HB 1001"],
                webhook_url="https://media.example/hook",
                webhook_secret=webhook_secret,
            )
        )

    assert tid == "tid-no-keyterms"
    assert len(sent) == 2
    assert sent[0]["speech_models"] == ["universal-3-pro"]
    assert sent[0]["keyterms_prompt"] == ["Clarke Tucker", "HB 1001"]
    assert sent[1]["speech_models"] == ["universal-3-pro"]
    assert "keyterms_prompt" not in sent[1]
    assert "word_boost" not in sent[1]
    assert sent[1]["webhook_url"] == "https://media.example/hook"
    assert client.last_submit_model == "universal-3-pro"
    assert client.last_submit_degraded == ["dropped_keyterms"]
    assert "400" in caplog.text
    assert "keyterms_prompt" in caplog.text
    assert api_key not in caplog.text
    assert webhook_secret not in caplog.text


def test_submit_400_without_keyterms_on_u3_pro_falls_back_to_u2_and_succeeds(monkeypatch, caplog):
    import logging

    api_key = "sk-super-secret-api-key"
    sent = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": f"speech_models universal-3-pro unavailable ({api_key})"}),
            (200, {"id": "tid-u2"}),
        ],
    )
    client = AssemblyAIClient(api_key)
    with caplog.at_level(logging.WARNING, logger="legtrack_media.transcription"):
        tid = asyncio.run(client.submit("https://cdn.example/hearing.mp3"))

    assert tid == "tid-u2"
    assert len(sent) == 2
    assert sent[0]["speech_models"] == ["universal-3-pro"]
    assert sent[1] == {
        "audio_url": "https://cdn.example/hearing.mp3",
        "speech_models": ["universal-2"],
        "speaker_labels": True,
        "language_code": "en_us",
        "punctuate": True,
        "format_text": True,
    }
    assert client.last_submit_model == "universal-2"
    assert client.last_submit_degraded == ["fallback_universal_2"]
    assert "400" in caplog.text
    assert "universal-2" in caplog.text
    assert api_key not in caplog.text


def test_submit_400_u3_with_keyterms_drops_keyterms_then_falls_back_to_u2(monkeypatch):
    sent = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": "keyterms_prompt rejected"}),
            (400, {"error": "speech_models universal-3-pro unsupported"}),
            (200, {"id": "tid-u2-after-drop"}),
        ],
    )
    client = AssemblyAIClient("test-key")
    tid = asyncio.run(
        client.submit("https://cdn.example/hearing.mp3", word_boost=["Clarke Tucker"])
    )

    assert tid == "tid-u2-after-drop"
    assert len(sent) == 3
    assert sent[0]["speech_models"] == ["universal-3-pro"]
    assert sent[0]["keyterms_prompt"] == ["Clarke Tucker"]
    assert sent[1]["speech_models"] == ["universal-3-pro"]
    assert "keyterms_prompt" not in sent[1]
    assert sent[2]["speech_models"] == ["universal-2"]
    assert "keyterms_prompt" not in sent[2]
    assert client.last_submit_model == "universal-2"
    assert client.last_submit_degraded == ["dropped_keyterms", "fallback_universal_2"]


@pytest.mark.parametrize(
    "status, body, cause",
    [
        (401, {"error": "Invalid API key private-key"}, "ASSEMBLYAI_AUTH_BLOCKED"),
        (402, {"error": "Payment required private-key"}, "ASSEMBLYAI_BILLING_BLOCKED"),
        (403, {"error": "Forbidden private-key"}, "ASSEMBLYAI_AUTH_BLOCKED"),
        (429, {"error": "Too many requests private-key"}, "ASSEMBLYAI_QUOTA_BLOCKED"),
        (400, {"error": "Your current account balance is negative. private-key"}, "ASSEMBLYAI_BILLING_BLOCKED"),
        (400, {"error": "Please update your billing details private-key"}, "ASSEMBLYAI_BILLING_BLOCKED"),
    ],
)
def test_submit_blocked_refusals_never_do_degraded_retries(monkeypatch, status, body, cause):
    from legtrack_media.transcription import AssemblyAIBlockedError

    sent = _install_sequenced_post(
        monkeypatch,
        [
            (status, body),
            (200, {"id": "should-never-be-called"}),
        ],
    )
    with pytest.raises(AssemblyAIBlockedError) as error:
        asyncio.run(
            AssemblyAIClient("private-key").submit(
                "https://cdn.example/hearing.mp3",
                word_boost=["Clarke Tucker"],
            )
        )
    assert error.value.cause == cause
    assert "private-key" not in str(error.value)
    assert len(sent) == 1


def test_submit_blocked_on_second_attempt_stops_immediately(monkeypatch):
    from legtrack_media.transcription import AssemblyAIBlockedError

    sent = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": "keyterms_prompt rejected"}),
            (402, {"error": "Payment required"}),
            (200, {"id": "should-never-be-called"}),
        ],
    )
    with pytest.raises(AssemblyAIBlockedError) as error:
        asyncio.run(
            AssemblyAIClient("test-key").submit(
                "https://cdn.example/hearing.mp3",
                word_boost=["Clarke Tucker"],
            )
        )
    assert error.value.cause == "ASSEMBLYAI_BILLING_BLOCKED"
    assert len(sent) == 2


def test_submit_unrecoverable_400_exhausts_degraded_attempts_and_raises_cleanly(monkeypatch):
    from legtrack_media.transcription import AssemblyAIError

    sent = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": "keyterms_prompt invalid private-body"}),
            (400, {"error": "speech_models invalid private-body"}),
            (400, {"error": "audio_url invalid private-body"}),
        ],
    )
    with pytest.raises(AssemblyAIError) as error:
        asyncio.run(
            AssemblyAIClient("private-key").submit(
                "https://example.invalid/private",
                word_boost=["Clarke Tucker"],
            )
        )
    assert len(sent) == 3
    assert str(error.value) == "submit HTTP 400; fields=audio_url"
    assert "private" not in str(error.value)


def test_submit_universal_2_400_behavior_never_repeats_model_fallback(monkeypatch):
    from legtrack_media.transcription import AssemblyAIError

    # Without keyterms on universal-2: 1 attempt only, raises cleanly.
    sent = _install_sequenced_post(
        monkeypatch,
        [(400, {"error": "audio_url unreadable"})],
    )
    with pytest.raises(AssemblyAIError) as error:
        asyncio.run(
            AssemblyAIClient("test-key").submit(
                "https://cdn.example/hearing.mp3",
                speech_model="universal-2",
            )
        )
    assert len(sent) == 1
    assert str(error.value) == "submit HTTP 400; fields=audio_url"

    # With keyterms on universal-2: drops keyterms once and succeeds.
    sent2 = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": "keyterms_prompt rejected"}),
            (200, {"id": "tid-u2-no-kt"}),
        ],
    )
    client = AssemblyAIClient("test-key")
    tid = asyncio.run(
        client.submit(
            "https://cdn.example/hearing.mp3",
            word_boost=["Clarke Tucker"],
            speech_model="universal-2",
        )
    )
    assert tid == "tid-u2-no-kt"
    assert len(sent2) == 2
    assert sent2[0]["speech_models"] == ["universal-2"] and "keyterms_prompt" in sent2[0]
    assert sent2[1]["speech_models"] == ["universal-2"] and "keyterms_prompt" not in sent2[1]
    assert client.last_submit_model == "universal-2"
    assert client.last_submit_degraded == ["dropped_keyterms"]


def test_submit_500_does_not_degrade_or_retry(monkeypatch):
    from legtrack_media.transcription import AssemblyAIError

    sent = _install_sequenced_post(
        monkeypatch,
        [
            (500, {"error": "upstream error"}),
            (200, {"id": "should-never-be-called"}),
        ],
    )
    with pytest.raises(AssemblyAIError) as error:
        asyncio.run(
            AssemblyAIClient("test-key").submit(
                "https://cdn.example/hearing.mp3",
                word_boost=["Clarke Tucker"],
            )
        )
    assert len(sent) == 1
    assert str(error.value) == "submit HTTP 500; fields=unspecified"


async def test_worker_transcribe_records_degraded_model_on_400_fallback(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from legtrack_media import worker

    sent = _install_sequenced_post(
        monkeypatch,
        [
            (400, {"error": "keyterms_prompt rejected"}),
            (400, {"error": "universal-3-pro unsupported"}),
            (200, {"id": "tid-u2-fallback"}),
        ],
    )

    executed_params: list[dict] = []

    class _FakeDB:
        async def execute(self, stmt):
            executed_params.append(dict(stmt.compile().params))

    @asynccontextmanager
    async def _fake_scope():
        yield _FakeDB()

    monkeypatch.setattr(worker, "session_scope", _fake_scope)
    monkeypatch.setattr(
        worker,
        "get_settings",
        lambda: SimpleNamespace(
            assemblyai_api_key="test-key",
            assemblyai_word_boost=True,
            assemblyai_speech_model="universal-3-pro",
            assemblyai_webhook_url="",
            assemblyai_webhook_secret="",
        ),
    )
    monkeypatch.setattr(worker, "get_context_keyterms", AsyncMock(return_value=["Clarke Tucker"]))

    hearing = SimpleNamespace(
        id=uuid4(),
        arkleg_hearing_id="h-test",
        audio_url="https://cdn.example/hearing.mp3",
        assemblyai_transcript_id=None,
        post_processing_flags={},
        platform_scheduled_meeting_id=uuid4(),
        jurisdiction="AR",
        committee_id_ext=None,
    )

    outcome = await worker.transcribe_one_hearing(hearing)

    assert outcome == "submitted"
    assert len(sent) == 3
    assert len(executed_params) == 1
    assert executed_params[0]["assemblyai_transcript_id"] == "tid-u2-fallback"
    job = executed_params[0]["post_processing_flags"]["assemblyai_job"]
    assert job["speech_model"] == "universal-2"
    assert job["degraded"] == ["dropped_keyterms", "fallback_universal_2"]
