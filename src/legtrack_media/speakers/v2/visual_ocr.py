"""Cloud-only desk nameplate & chyron OCR for speaker-ID v2.

Calls the isolated Modal Serverless L4 frame extractor (`extract_sliq_frames`)
and reads sparse 720p frames via OpenRouter (`google/gemini-3.8-flash`, strict
JSON schema). Zero local ffmpeg or video download.

Empirical basis (12 AR SLIQ hearings, 2026-12-15, $0.035/hearing):
- 100% (12/12) of AR hearings have readable desk nameplates (~10.4 names/hrg).
- Tight single-desk shots (1 resolved person on a desk nameplate) emit a
  turn-level `video` family signal + corroboration receipt (`desk_nameplate`).
- Wide dais shots (2+ nameplates) NEVER guess a single speaker; they emit
  `room_present` (to narrow co-chair candidates in `chair_step`) and non-member
  staff names seen at the dais for People DB telemetry.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from .chair import CUE as CHAIR_CUE
from .chair import INBOUND as CHAIR_INBOUND
from .reader import Identity, _name_toks, ext_identity, leg_identity, resolve_leg

log = logging.getLogger("media.speaker_v2.visual_ocr")

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODAL_FRAME_FN = "extract_sliq_frames"
BATCH_SIZE = 5
TURN_MATCH_TOLERANCE_MS = 1500

VALID_SHOT_TYPES = (
    "wide_room",
    "podium_speaker",
    "desk_member",
    "slide_screen",
    "title_card",
    "split_screen",
    "blank_or_slate",
    "other",
)

OCR_SCHEMA: dict[str, Any] = {
    "name": "speaker_v2_nameplate_ocr",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["frames"],
        "properties": {
            "frames": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "frame_ts",
                        "shot_type",
                        "chyron_text",
                        "nameplate_text",
                        "slide_title",
                        "readable_person_names",
                    ],
                    "properties": {
                        "frame_ts": {"type": "number"},
                        "shot_type": {"type": "string", "enum": list(VALID_SHOT_TYPES)},
                        "chyron_text": {"type": ["string", "null"]},
                        "nameplate_text": {"type": ["string", "null"]},
                        "slide_title": {"type": ["string", "null"]},
                        "readable_person_names": {"type": "array", "items": {"type": "string"}},
                    },
                },
            }
        },
    },
}

_PROMPT = (
    "You are reading video frames from a state legislative committee hearing. "
    "For each image in order (timestamps given), transcribe ONLY clearly legible text "
    "(never guess blurry letters): lower-third broadcast chyron, desk nameplate(s), "
    "slide title, and any legible person names. Classify shot_type strictly. "
    "Return JSON matching the schema."
)

_CHAMBER_PREFIX = re.compile(r"^\s*(?:(rep\.?|representative)|(sen\.?|senator))\s+(.+)$", re.I)
_TRAILING_CHAMBER = re.compile(r"\s+(?:house|senate|chair|co-?chair)\s*$", re.I)


@dataclass
class VisualOCRResult:
    turn_signals: dict[int, Identity] = field(default_factory=dict)
    turn_receipts: dict[int, dict[str, Any]] = field(default_factory=dict)
    conflicts: set[int] = field(default_factory=set)
    room_present: set[str] = field(default_factory=set)
    staff_names: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def select_ocr_timestamps(turns: list[Any], max_frames: int = 16) -> list[float]:
    """Deterministically pick high-value frame timestamps (seconds) from hearing turns."""
    if not turns or max_frames <= 0:
        return []
    ordered = sorted(turns, key=lambda s: int(s.start_ms))
    chosen: list[float] = []

    def add(ts_s: float) -> bool:
        if len(chosen) >= max_frames or ts_s < 0:
            return False
        if any(abs(ts_s - prev) < 4.0 for prev in chosen):
            return False
        chosen.append(round(ts_s, 2))
        return True

    def sample_point(seg: Any) -> float:
        st, en = int(seg.start_ms), int(seg.end_ms)
        dur = max(0, en - st)
        # 30% into the turn gives cameras time to finish cutting to the speaker's desk.
        return (st + min(dur * 0.35, 4000.0)) / 1000.0

    # 1. Early procedural / chair-cue turns (pinpoint dais chair seats).
    chair_hits = 0
    for s in ordered:
        text = s.text or ""
        if (
            int(s.end_ms) - int(s.start_ms) >= 3000
            and (CHAIR_CUE.search(text) or CHAIR_INBOUND.search(text))
            and add(sample_point(s))
        ):
            chair_hits += 1
            if chair_hits >= 4:
                break

    # 2. First two long turns per distinct diarization label.
    by_label: dict[str, list[Any]] = {}
    for s in ordered:
        lbl = (s.diarization_label or "").strip()
        if lbl and int(s.end_ms) - int(s.start_ms) >= 6000:
            by_label.setdefault(lbl, []).append(s)

    for round_idx in (0, 1):
        for lbl in sorted(by_label):
            if round_idx < len(by_label[lbl]):
                add(sample_point(by_label[lbl][round_idx]))

    # 3. Fill remaining budget evenly across substantial turns.
    long_turns = [s for s in ordered if int(s.end_ms) - int(s.start_ms) >= 5000] or ordered
    if len(chosen) < max_frames and long_turns:
        step = max(1, len(long_turns) // max(1, max_frames - len(chosen)))
        for s in long_turns[::step]:
            add(sample_point(s))

    return sorted(chosen)[:max_frames]


def _clean_plate_name(raw: str) -> tuple[str | None, str]:
    """Return (chamber_hint 'H'|'S'|None, cleaned_name)."""
    text = re.sub(r"\s+", " ", (raw or "").strip()).strip(".,;:|")
    if not text:
        return None, ""
    chamber: str | None = None
    m = _CHAMBER_PREFIX.match(text)
    if m:
        chamber = "H" if m.group(1) else "S"
        text = m.group(3).strip()
    elif re.search(r"\bhouse\b", text, re.I):
        chamber = "H"
    elif re.search(r"\bsenate\b", text, re.I):
        chamber = "S"
    text = _TRAILING_CHAMBER.sub("", text).strip(".,;:| ")
    return chamber, text


def _resolve_nameplate_person(
    raw: str,
    legislators: list[dict],
    committee_legs: list[dict],
    known_externals: list[str],
) -> tuple[Identity | None, str | None]:
    """Resolve one OCR person name -> (Identity | None, unresolved_full_name | None)."""
    chamber, cleaned = _clean_plate_name(raw)
    if not cleaned:
        return None, None
    toks = _name_toks(cleaned, set())
    if not toks:
        return None, None

    def _pool(base: list[dict]) -> list[dict]:
        if not chamber:
            return base
        filtered = [r for r in base if str(r.get("chamber") or "").upper().startswith(chamber)]
        return filtered or base

    # Prefer committee roster first (disambiguates common surnames like Smith/Davis),
    # then full state roster.
    for base in (committee_legs, legislators):
        if not base:
            continue
        hit = resolve_leg(cleaned, _pool(base))
        if hit is not None:
            return leg_identity(hit), None

    # Check known external speakers (full 2+ token names only).
    if len(toks) >= 2:
        norm_clean = " ".join(toks)
        for ext in known_externals:
            if " ".join(_name_toks(ext, set())) == norm_clean:
                return ext_identity(ext), None
        # Keep well-formed full names (e.g. BLR staff desk plates like "Caitlyn Steele").
        words = [w for w in cleaned.split() if w[:1].isalpha()]
        if 2 <= len(words) <= 3 and all(w[0].isupper() for w in words):
            return None, " ".join(w.title() if w.isupper() else w for w in words)
    return None, None


def _turn_for_ts(ts_s: float, turns: list[Any]) -> int | None:
    ts_ms = round(ts_s * 1000)
    for s in turns:
        if int(s.start_ms) <= ts_ms <= int(s.end_ms):
            return int(s.idx)
    best_idx: int | None = None
    best_gap = TURN_MATCH_TOLERANCE_MS + 1
    for s in turns:
        gap = min(abs(ts_ms - int(s.start_ms)), abs(ts_ms - int(s.end_ms)))
        if gap < best_gap:
            best_gap = gap
            best_idx = int(s.idx)
    return best_idx


def resolve_visual_signals(
    records: list[dict[str, Any]],
    turns: list[Any],
    legislators: list[dict],
    known_externals: list[str] = (),
) -> VisualOCRResult:
    """Pure resolution of VLM frame OCR records into turn-level video signals & room roster."""
    out = VisualOCRResult()
    if not records or not turns:
        return out

    committee_legs = [r for r in legislators if r.get("committee")]
    staff_seen: dict[str, str] = {}
    per_turn: dict[int, list[tuple[Identity, dict[str, Any]]]] = {}

    for rec in records:
        shot = str(rec.get("shot_type") or "").strip().lower()
        if shot != "desk_member":
            continue
        raw_names = [n for n in (rec.get("readable_person_names") or []) if isinstance(n, str) and n.strip()]
        plate = str(rec.get("nameplate_text") or "").strip()
        if not raw_names and plate:
            raw_names = [plate]
        if not raw_names:
            continue

        resolved_ids: dict[str, Identity] = {}
        unresolved_count = 0
        for rn in raw_names:
            ident, staff_name = _resolve_nameplate_person(rn, legislators, committee_legs, list(known_externals))
            if ident is not None:
                resolved_ids[ident.key] = ident
                if ident.key.startswith("leg:"):
                    out.room_present.add(ident.key)
            else:
                unresolved_count += 1
                if staff_name:
                    staff_seen.setdefault(staff_name.casefold(), staff_name)

        # Tight single-desk shot: exactly 1 resolved person AND no extra unresolved person on frame.
        if len(resolved_ids) == 1 and unresolved_count == 0:
            ts_s = float(rec.get("frame_ts") or 0.0)
            turn_idx = _turn_for_ts(ts_s, turns)
            if turn_idx is None:
                continue
            ident = next(iter(resolved_ids.values()))
            receipt = {
                "key": ident.key,
                "cue_kind": "desk_nameplate",
                "cue_seg_idx": turn_idx,
                "cue_quote": (plate or raw_names[0])[:120],
                "frame_ts": round(ts_s, 2),
            }
            per_turn.setdefault(turn_idx, []).append((ident, receipt))

    for turn_idx, items in per_turn.items():
        keys = {ident.key for ident, _ in items}
        if len(keys) == 1:
            out.turn_signals[turn_idx] = items[0][0]
            out.turn_receipts[turn_idx] = items[0][1]
        else:
            out.conflicts.add(turn_idx)

    out.staff_names = sorted(staff_seen.values())
    return out


def _extract_frames_modal_sync(
    video_url: str, timestamps_s: list[float], hearing_id: str, app_name: str
) -> dict[str, Any]:
    import modal  # lazy import: media-api web does not require modal at startup

    fn = modal.Function.from_name(app_name, MODAL_FRAME_FN)
    return fn.remote(video_url=video_url, timestamps_s=timestamps_s, hearing_id=hearing_id)


async def _read_frames_openrouter(
    frames: list[dict[str, Any]], *, api_key: str, model: str
) -> tuple[list[dict[str, Any]], float]:
    records: list[dict[str, Any]] = []
    total_cost = 0.0
    async with httpx.AsyncClient(timeout=60.0) as client:
        for i in range(0, len(frames), BATCH_SIZE):
            batch = frames[i : i + BATCH_SIZE]
            content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": _PROMPT + "\nFrame timestamps (seconds): "
                    + ", ".join(f"{float(f.get('ts_s', 0.0)):.2f}" for f in batch),
                }
            ]
            for f in batch:
                b64 = f.get("jpeg_b64") or f.get("image_b64")
                if not b64:
                    continue
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })
            if len(content) <= 1:
                continue
            resp = await client.post(
                OPENROUTER_CHAT_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": content}],
                    "response_format": {"type": "json_schema", "json_schema": OCR_SCHEMA},
                    "provider": {"data_collection": "deny"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            if usage.get("cost") is not None:
                total_cost += float(usage["cost"])
            raw = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            parsed = json.loads(raw)
            batch_frames = parsed.get("frames") if isinstance(parsed, dict) else []
            if isinstance(batch_frames, list):
                for idx, item in enumerate(batch_frames):
                    if isinstance(item, dict):
                        if "frame_ts" not in item and idx < len(batch):
                            item["frame_ts"] = float(batch[idx].get("ts_s", 0.0))
                        records.append(item)
    return records, round(total_cost, 6)


async def run_visual_ocr(
    hearing: Any,
    turns: list[Any],
    legislators: list[dict],
    known_externals: list[str],
    settings: Any,
) -> VisualOCRResult:
    """Fail-isolated cloud desk-nameplate OCR pass for one hearing."""
    mode = getattr(settings, "speaker_v2_visual_ocr_mode", "off")
    if mode not in ("shadow", "live"):
        return VisualOCRResult(stats={"mode": "off"})

    video_url = (getattr(hearing, "video_url", None) or "").strip()
    if not video_url.startswith("https://"):
        return VisualOCRResult(stats={"mode": mode, "skipped": "no_video_url"})

    api_key = (getattr(settings, "openrouter_speakers_api_key", "") or getattr(settings, "openrouter_api_key", "")).strip()
    if not api_key:
        return VisualOCRResult(stats={"mode": mode, "skipped": "no_openrouter_key"})

    if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")):
        return VisualOCRResult(stats={"mode": mode, "skipped": "no_modal_tokens"})

    max_frames = int(getattr(settings, "speaker_v2_visual_ocr_max_frames", 16))
    app_name = getattr(settings, "speaker_v2_visual_ocr_modal_app", "stategov-asr-bench")
    model = getattr(settings, "speaker_v2_visual_ocr_model", "google/gemini-3.8-flash")
    timestamps = select_ocr_timestamps(turns, max_frames=max_frames)
    if not timestamps:
        return VisualOCRResult(stats={"mode": mode, "skipped": "no_timestamps"})

    try:
        modal_res = await asyncio.to_thread(
            _extract_frames_modal_sync, video_url, timestamps, str(hearing.id), app_name
        )
        frames = (modal_res or {}).get("frames") or []
        modal_cost = float((modal_res or {}).get("gpu_cost_usd") or 0.0)
        if not frames:
            return VisualOCRResult(stats={"mode": mode, "frames_extracted": 0, "skipped": "no_frames"})
        records, vlm_cost = await _read_frames_openrouter(frames, api_key=api_key, model=model)
        result = resolve_visual_signals(records, turns, legislators, known_externals)
        result.stats = {
            "mode": mode,
            "model": model,
            "modal_app": app_name,
            "frames_extracted": len(frames),
            "frames_analyzed": len(records),
            "single_desk_signals": len(result.turn_signals),
            "visual_conflicts": len(result.conflicts),
            "room_present_count": len(result.room_present),
            "staff_names": result.staff_names,
            "cost_usd": round(modal_cost + vlm_cost, 6),
        }
        return result
    except Exception as exc:
        log.warning("  speaker_v2 visual_ocr failed (non-fatal) for %s: %s", getattr(hearing, "id", "?"), exc)
        return VisualOCRResult(stats={"mode": mode, "error": f"{type(exc).__name__}: {exc}"[:200]})
