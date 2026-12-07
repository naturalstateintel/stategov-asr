"""Roll-call detector — non-attributing in M1 (returns []).

Names inside a roll call / vote read are a list being recited, not the speaker,
so this never attributes and never suggests. Its only future role is to SUPPRESS
self-intro inside roll-call turns (handled via patterns.ROLL_CALL_MARKERS in the
self-intro reasons). Returns [] in M1.
"""
from __future__ import annotations

from typing import Any

from .findings import EvidenceFinding


def detect_roll_call(by_label: dict[str, list[Any]], **_: Any) -> list[EvidenceFinding]:
    return []
