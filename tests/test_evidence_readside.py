"""Read-side handling of text-evidence candidates (no voiceprint).

Pure helpers, no DB: evidence candidates hydrate from legislator_id /
external_speaker_id, and the negative filter keys on identity (not the literal
'None') so distinct evidence candidates don't collide.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

from legtrack_media.api.admin import (
    _candidate_reject_keys,
    _drop_rejected,
    _evidence_candidate_out,
)
from legtrack_media.schemas import CandidateOut

LID = "11111111-1111-1111-1111-111111111111"
EID = uuid.UUID("22222222-2222-2222-2222-222222222222")
LEGS = {LID: {"full_name": "Clarke Tucker", "chamber": "S", "party": "D", "arkleg_member_id": "123"}}
EXTS = {EID: SimpleNamespace(display_name="Paula Stone", notes="DHS")}


def test_evidence_legislator_candidate_has_no_voiceprint_and_evidence_source():
    c = _evidence_candidate_out(
        {"source": "evidence", "legislator_id": LID, "similarity": 1.0,
         "reasons": ["Recognized by the chair"]},
        LEGS, {},
    )
    assert c is not None
    assert c.voice_profile_id is None
    assert c.source == "evidence"
    assert str(c.legislator_id) == LID
    assert c.name == "Clarke Tucker"
    assert c.reasons == ["Recognized by the chair"]


def test_evidence_external_candidate():
    c = _evidence_candidate_out(
        {"source": "evidence", "external_speaker_id": str(EID), "similarity": 1.0},
        {}, EXTS,
    )
    assert c is not None and c.voice_profile_id is None
    assert c.speaker_kind == "external" and c.name == "Paula Stone"


def test_evidence_candidate_unresolvable_returns_none():
    assert _evidence_candidate_out(
        {"source": "evidence", "legislator_id": "deadbeef-0000-0000-0000-000000000000"},
        LEGS, {},
    ) is None
    assert _evidence_candidate_out({"source": "evidence"}, LEGS, EXTS) is None


def test_reject_keys_distinguish_voice_and_evidence():
    voice = CandidateOut(voice_profile_id=uuid.uuid4(), speaker_kind="legislator", name="x",
                         similarity=0.7, confidence=0.7, role="Senator")
    ev = CandidateOut(voice_profile_id=None, speaker_kind="legislator",
                      legislator_id=uuid.UUID(LID), name="Clarke Tucker", similarity=1.0,
                      confidence=1.0, role="Senator", source="evidence")
    assert _candidate_reject_keys(voice) == {str(voice.voice_profile_id)}
    assert _candidate_reject_keys(ev) == {f"leg:{LID}"}


def test_drop_rejected_evidence_does_not_nuke_others():
    ev1 = CandidateOut(voice_profile_id=None, speaker_kind="legislator",
                       legislator_id=uuid.UUID(LID), name="Clarke Tucker",
                       similarity=1.0, confidence=1.0, role="Senator", source="evidence")
    ev2 = CandidateOut(voice_profile_id=None, speaker_kind="external",
                       external_speaker_id=EID, name="Paula Stone",
                       similarity=1.0, confidence=1.0, role="External Speaker", source="evidence")
    voice = CandidateOut(voice_profile_id=uuid.uuid4(), speaker_kind="legislator",
                         name="y", similarity=0.6, confidence=0.6, role="Senator")
    # Reject only ev1 (by leg key): ev2 and the voice candidate survive.
    kept = _drop_rejected([ev1, ev2, voice], [f"leg:{LID}"])
    assert ev1 not in kept and ev2 in kept and voice in kept
