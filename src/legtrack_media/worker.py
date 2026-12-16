"""Media worker — speaker-matching pass.

For each hearing with `ingest_status='transcribing'`, run SpeechBrain
against the Bunny audio + already-imported transcript_segments, match
against voice_profiles, fill in legislator_id on segments, advance to
`matched`.

Future: this is also where AssemblyAI submission will live for NEW
hearings (step 3 of the plan). For now it processes the imported v1
backlog.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
import uuid
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import and_, case, delete, func, not_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from . import stages
from .ai_content.handoff import run_due_check as run_due_handoff_check
from .ai_content.sweep import run_fast_path as run_moments_fast_path
from .ai_content.sweep import run_sweep as run_ai_content_sweep
from .chaptering import chapter_hearing
from .config import get_settings
from .db import session_scope
from .dedup import detect_doubling
from .entity_correction import apply_corrections, load_lexicon
from .framing import frame_pending_moments
from .live_provisional import without_marker
from .models import (
    LOCAL_JURISDICTION,
    Hearing,
    HearingWitness,
    SpeakerReviewQueue,
    TranscriptSegment,
    VoiceProfile,
)
from .platform import get_committee_members, get_context_keyterms, get_legislators
from .platform_link import relink_unlinked
from .rematch import rematch_pending
from .speakers.embeddings import extract_speaker_embeddings_from_url
from .speakers.evidence import run_evidence_pass
from .speakers.profiles import attribution_evidence, best_match, centroid, top_matches
from .speakers.segment_repair import is_repair_piece, not_repair_piece
from .speakers.turns import rebuild_turns_for_hearing
from .transcription import (
    DEFAULT_SPEECH_MODEL,
    MAX_CONTEXT_KEYTERMS,
    MAX_WORD_BOOST,
    AssemblyAIBlockedError,
    AssemblyAIClient,
    AssemblyAIError,
    build_word_boost,
    classify_account_block,
    utterances_to_segments,
)
from .witnesses import capture_witnesses

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("media.worker")

POLL_INTERVAL_SECONDS = int(os.environ.get("WORKER_POLL_INTERVAL", "60"))
# Default batch is intentionally modest — one heavy AssemblyAI/SpeechBrain
# round per cycle. Bump via env when draining a backlog (e.g. WORKER_BATCH=10
# to chew through audio_missing-failing hearings quickly).
PROCESS_BATCH = int(os.environ.get("WORKER_BATCH", "5"))
# Trickle loop: periodically re-match the pending backlog against the
# CURRENT voice profiles so operator-enrolled profiles retroactively improve
# already-matched hearings. Set WORKER_REMATCH_ENABLED=0 to disable (kill switch
# — falls back to the manual `python -m legtrack_media.rematch --apply`).
REMATCH_ENABLED = os.environ.get("WORKER_REMATCH_ENABLED", "1").lower() not in (
    "0", "false", "no", "",
)
# Sweeps are bounded independently of ingest polling: profiles/pending labels
# are reconsidered within this interval (plus a poll/batch). Zero restores the
# previous every-poll behavior. No queue state or matching gates are changed.
REMATCH_INTERVAL_SECONDS = max(0, int(os.environ.get("WORKER_REMATCH_INTERVAL", "900")))
# Trickle loop: periodically re-resolve the platform link for still-unlinked
# hearings (AR VPS payloads routinely omit the slug; the platform ingester can
# also land a meeting AFTER its recording was ingested). Set
# WORKER_RELINK_ENABLED=0 to disable (kill switch — falls back to the manual
# `python -m scripts.backfill_platform_link`).
RELINK_ENABLED = os.environ.get("WORKER_RELINK_ENABLED", "1").lower() not in (
    "0", "false", "no", "",
)
RELINK_INTERVAL_SECONDS = int(os.environ.get("WORKER_RELINK_INTERVAL", "900"))
# Speaker-naming resume sweep (speakers/v2/resume.py): at boot, then at most once
# per interval, re-run v2 on one matched hearing a restart left unnamed.
SPEAKER_V2_RESUME_INTERVAL_SECONDS = int(os.environ.get("WORKER_SPEAKER_V2_RESUME_INTERVAL", "600"))
# Trickle loop: frame pending clip-feed moments (V1 static 9x16 smart crop,
# specs/clip-feed-vertical-crop.md). Throttled; batch per sweep is modest —
# each moment costs one ffmpeg span download + CPU face detection. Kill via
# WORKER_FRAMING_ENABLED=0.
FRAMING_ENABLED = os.environ.get("WORKER_FRAMING_ENABLED", "1").lower() not in (
    "0", "false", "no", "",
)
FRAMING_INTERVAL_SECONDS = int(os.environ.get("WORKER_FRAMING_INTERVAL", "120"))
FRAMING_BATCH = int(os.environ.get("WORKER_FRAMING_BATCH", "10"))

# Core AI content (moments + cited recaps, specs/core-ai-content.md). Runs as a
# background task so a slow model call never holds up matching. Kill with
# WORKER_AI_CONTENT_ENABLED=0; the pass also does nothing without its key.
AI_CONTENT_ENABLED = os.environ.get("WORKER_AI_CONTENT_ENABLED", "1").lower() not in (
    "0", "false", "no", "off",
)
AI_CONTENT_INTERVAL_SECONDS = int(os.environ.get("WORKER_AI_CONTENT_INTERVAL", "900"))
AI_CONTENT_BATCH = int(os.environ.get("WORKER_AI_CONTENT_BATCH", "2"))
# Moments fast path (W106B spec 4.3 step 3): run the moments pass for ONE
# hearing right after its speaker attribution finishes, instead of waiting up
# to AI_CONTENT_INTERVAL_SECONDS for the sweep. Kill with
# WORKER_MOMENTS_FAST_PATH=0; the sweep still picks the hearing up.
MOMENTS_FAST_PATH = os.environ.get("WORKER_MOMENTS_FAST_PATH", "1").lower() not in (
    "0", "false", "no", "off",
)
# Hearings dated today in the legislature's timezone are taken ahead of the
# backlog in every worker queue (W106B spec 4.3 step 2).
LEGISLATURE_TZ = ZoneInfo("America/Chicago")


def today_local() -> date:
    return datetime.now(LEGISLATURE_TZ).date()


def today_first(today: date | None = None):
    """ORDER BY term: today's hearings (0) before the backlog (1). Within each
    group the caller's own order (oldest first) still applies."""
    return case((Hearing.date == (today or today_local()), 0), else_=1)


async def load_voice_profiles(
    db: AsyncSession,
) -> list[tuple[uuid.UUID, list[float]]]:
    """Load (voice_profile_id, centroid) pairs for matching. Kind is
    intentionally not surfaced here — match-time only cares about which
    profile won; the admin hydration layer resolves kind+identity from
    the profile row at display time.

    Quarantined profiles are excluded: a profile proven to be a different person
    than it claims will happily match at high similarity and write a wrong name
    (Dwight Tosh's profile scored 0.910 on a cluster that was someone else). When
    ``voice_require_verified_profiles`` is on, a profile must also have passed the
    independent identity check before it may auto-attribute anything.
    """
    total = (await db.execute(select(func.count()).select_from(VoiceProfile))).scalar() or 0
    stmt = select(VoiceProfile.id, VoiceProfile.centroid).where(
        VoiceProfile.quarantined_at.is_(None)
    )
    require_verified = get_settings().voice_require_verified_profiles
    if require_verified:
        stmt = stmt.where(VoiceProfile.identity_verified_at.isnot(None))
    rows = (await db.execute(stmt)).all()

    # FAIL CLOSED, LOUDLY. Requiring verification is deliberate — an unchecked
    # profile can be a different person and still match at 0.9 — but it means
    # voice attribution does nothing at all until scripts/verify_profiles.py has
    # run. That is the safe direction and a silent one, so say it plainly rather
    # than let someone read the drop as a regression.
    if require_verified and total and len(rows) < total * 0.5:
        log.warning(
            "  voice matching is using %d of %d profiles: VOICE_REQUIRE_VERIFIED_PROFILES "
            "is on and the rest have not passed the identity check. Keep naming "
            "gated until independent human-labelled references have been reviewed; "
            "completed transcripts remain available with anonymous speaker labels.",
            len(rows), total,
        )
    return [(profile_id, list(c)) for profile_id, c in rows]


async def load_hearing_by_status(
    db: AsyncSession, statuses: list[str]
) -> Hearing | None:
    stmt = (
        select(Hearing)
        # Superseded duplicate rows (0021) are shadow rows — never transcribe
        # or post-process them.
        .where(
            Hearing.ingest_status.in_(statuses),
            Hearing.superseded_by_hearing_id.is_(None),
        )
        .order_by(today_first(), Hearing.ingest_status_at.asc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


def _transcription_queue(*, in_flight: bool):
    """`downloaded`, non-superseded hearings: those holding an AssemblyAI job
    (in_flight=True) or still waiting to be submitted (False). Oldest first.

    A hearing the live service heard waits for live_handoff.py to build its record from the
    live words, until it is rejected there or `live_handoff_wait_minutes` pass."""
    tid = Hearing.assemblyai_transcript_id
    waiting = []
    if not in_flight:
        # The VPS fast path posts a hearing ready with its video first and its
        # MP3 a few minutes later; until the audio lands there is nothing to
        # transcribe, so the hearing waits instead of failing audio_missing.
        waiting.append(Hearing.audio_url.isnot(None))
    wait = getattr(get_settings(), "live_handoff_wait_minutes", 0)
    if not in_flight and wait > 0:
        waiting.append(not_(and_(
            Hearing.post_processing_flags.contains({"live": {"status": "pending"}}),
            Hearing.ingest_status_at > datetime.now(UTC) - timedelta(minutes=wait),
        )))
    return (
        select(Hearing)
        .where(
            Hearing.ingest_status == "downloaded",
            Hearing.superseded_by_hearing_id.is_(None),
            tid.isnot(None) if in_flight else tid.is_(None),
            *waiting,
        )
        .order_by(today_first(), Hearing.ingest_status_at.asc())
    )


async def load_inflight_transcriptions(db: AsyncSession) -> list[Hearing]:
    return list((await db.execute(_transcription_queue(in_flight=True))).scalars().all())


async def load_unsubmitted_hearings(db: AsyncSession, limit: int) -> list[Hearing]:
    stmt = _transcription_queue(in_flight=False).limit(limit)
    return list((await db.execute(stmt)).scalars().all())


async def load_segments(
    db: AsyncSession, hearing_id: uuid.UUID
) -> list[TranscriptSegment]:
    stmt = (
        select(TranscriptSegment)
        .where(TranscriptSegment.hearing_id == hearing_id)
        .order_by(TranscriptSegment.idx.asc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def process_one_hearing(hearing: Hearing) -> str:
    """Run speaker matching for one hearing. Returns outcome string."""
    log.info("→ %s (%s)", hearing.arkleg_hearing_id, hearing.id)
    if hearing.jurisdiction == LOCAL_JURISDICTION:
        # City, county and school-board speakers are not legislators. Matching
        # them against legislator voice profiles could only put a wrong name on
        # a real person, so these keep their diarization labels and stop here.
        async with session_scope() as db:
            await db.execute(
                update(Hearing).where(Hearing.id == hearing.id).values(ingest_status="matched")
            )
        log.info("  local body: no legislator voice matching")
        return "local_no_voice_match"
    if not hearing.audio_url:
        log.warning("  no audio_url; skipping")
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(ingest_status="failed", ingest_error="audio_missing: no audio_url")
            )
        return "no_audio"

    # HEAD-check first — most v1-ported hearings don't have audio on Bunny.
    # Marks them permanently audio_missing so the worker doesn't retry every cycle.
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            head_resp = await client.head(hearing.audio_url)
        if head_resp.status_code == 404:
            async with session_scope() as db:
                await db.execute(
                    update(Hearing)
                    .where(Hearing.id == hearing.id)
                    .values(
                        ingest_status="failed",
                        ingest_error=f"audio_missing: bunny 404 {hearing.audio_url}",
                    )
                )
            log.info("  audio_missing — skipping")
            return "audio_missing"
        head_resp.raise_for_status()
    except httpx.HTTPError as exc:
        log.warning("  HEAD check failed (%s); attempting download anyway", exc)

    await _segment_repair_pass(hearing)

    # Snapshot what we need from the worker DB, then release the session
    # for the long-running CPU-heavy embedding extraction.
    async with session_scope() as db:
        segments = await load_segments(db, hearing.id)
        settings = get_settings()
        skip_v1 = getattr(settings, "speaker_v2_mode", "off") == "live" and not settings.v1_write_names
        profiles = [] if skip_v1 else await load_voice_profiles(db)
    if not segments:
        log.warning("  no segments; reverting to status=downloaded to re-submit")
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(
                    ingest_status="downloaded",
                    assemblyai_transcript_id=None,
                )
            )
        return "reverted_to_downloaded"
    if not profiles:
        # Transcript readiness must not depend on optional identity enrollment.
        # Preserve anonymous labels as actionable review work, without extracting
        # biometric embeddings or assigning any name against untrusted profiles.
        if not skip_v1:
            log.warning("  no trusted voice profiles; transcript ready, speaker review required")
        embeddings_by_label = {
            s.diarization_label: [] for s in segments
            if s.diarization_label and s.source_method == "unknown" and not is_repair_piece(s.evidence)
        }
    else:
        log.info("  segments=%d profiles=%d", len(segments), len(profiles))
        # Moved pieces (segment repair) never feed a voice vector.
        seg_dicts = [
            {"speaker": s.diarization_label, "start_ms": s.start_ms, "end_ms": s.end_ms}
            for s in segments if s.diarization_label and not is_repair_piece(s.evidence)
        ]
        embeddings_by_label = await asyncio.to_thread(
            extract_speaker_embeddings_from_url, hearing.audio_url, seg_dicts
        )
        log.info("  extracted embeddings for %d labels", len(embeddings_by_label))

    # Compute per-label centroid + top-N candidates + best-match decision.
    # `match.legislator_id` is named historically — after the polymorphic
    # change (alembic 0006) it carries voice_profile_id. The matcher is
    # kind-agnostic; only admin-side hydration cares whether the winning
    # profile is a legislator or an external speaker.
    # Voice only auto-claims a label when it's confident at/above this bar; below
    # it the label falls to the text-evidence (chair-recognition) pass + review
    # queue. Raising it makes procedure win unless voice is extremely sure — the
    # config knob (VOICE_MATCH_THRESHOLD) is the "how sure must voice be to
    # override procedure" lever.
    vmt = get_settings().voice_match_threshold
    # Runner-up gate. Without it the auto-writer was 77.8% precise over 18
    # hearings (6 wrong names in 27 assignments): a cluster whose true speaker is
    # simply not enrolled still clears 0.82 against the nearest stranger, and
    # nothing about that score says "the right answer is absent". Requiring the
    # winner to beat the next DIFFERENT person by a margin is what separates
    # "this is her" from "she is the closest of the people we happen to know".
    vmm = get_settings().voice_match_margin
    label_to_centroid: dict[str, list[float]] = {}
    label_to_match: dict[str, tuple[uuid.UUID, float] | None] = {}
    for label, embs in embeddings_by_label.items():
        if not embs:
            label_to_centroid[label] = []
            label_to_match[label] = None
            continue
        c = centroid(embs)
        label_to_centroid[label] = c
        match = best_match(c, profiles, threshold=vmt, margin=vmm)
        label_to_match[label] = (
            (match.legislator_id, match.similarity) if match else None
        )

    matched = sum(1 for v in label_to_match.values() if v)
    if matched and not getattr(get_settings(), "v1_write_names", False):
        # TAL-37: v1 no longer writes names. Every label goes to the review
        # queue, where the v1 match shows up as the top candidate (top_matches
        # in _build_review_row) for an operator to confirm. v2 runs after this.
        log.info(
            "  V1_WRITE_NAMES off: %d v1 voice match(es) kept as review candidates, "
            "no names written", matched,
        )
        # A matched label with no 'unknown' segment left (all human verdicts)
        # was a no-op before and got no review row; keep it that way.
        open_labels = {
            s.diarization_label for s in segments
            if s.source_method == "unknown" and not is_repair_piece(s.evidence)
        }
        gated_closed = {
            label for label, m in label_to_match.items() if m and label not in open_labels
        }
        label_to_match = {
            label: None for label in label_to_match if label not in gated_closed
        }
        matched = 0
    unmatched_labels = [label for label, m in label_to_match.items() if m is None]
    log.info(
        "  matched %d/%d labels above threshold (%d to review queue)",
        matched, len(label_to_match), len(unmatched_labels),
    )

    # Group segments by label for both the matched UPDATE and the queue payload
    segments_by_label: dict[str, list[TranscriptSegment]] = {}
    for s in segments:
        if is_repair_piece(s.evidence):
            continue
        if s.diarization_label and (profiles or s.source_method == "unknown"):
            segments_by_label.setdefault(s.diarization_label, []).append(s)

    review_rows = [
        _build_review_row(
            hearing,
            label,
            segments_by_label.get(label, []),
            label_to_centroid[label],
            embeddings_by_label.get(label, []),
            profiles,
        )
        for label in unmatched_labels
    ]

    # For matched profiles we need to resolve the kind+identity to set the right
    # transcript_segments column — legislator_id for legislator profiles,
    # external_speaker_id for external (witness/agency/public) profiles.
    matched_profile_ids = {m[0] for m in label_to_match.values() if m is not None}
    async with session_scope() as db:
        profile_kinds: dict[uuid.UUID, tuple[str, uuid.UUID | None, uuid.UUID | None]] = {}
        if matched_profile_ids:
            rows = (
                await db.execute(
                    select(
                        VoiceProfile.id,
                        VoiceProfile.speaker_kind,
                        VoiceProfile.legislator_id,
                        VoiceProfile.external_speaker_id,
                    ).where(VoiceProfile.id.in_(matched_profile_ids))
                )
            ).all()
            profile_kinds = {row[0]: (row[1], row[2], row[3]) for row in rows}

    async with session_scope() as db:
        # Apply matches: update segments per-label
        for label, m in label_to_match.items():
            if m is None:
                continue
            profile_id, sim = m
            kind_id = profile_kinds.get(profile_id)
            kind = kind_id[0] if kind_id else ""
            legid_for_segment = kind_id[1] if kind == "legislator" else None
            extid_for_segment = kind_id[2] if kind == "external" else None
            await db.execute(
                update(TranscriptSegment)
                .where(
                    TranscriptSegment.hearing_id == hearing.id,
                    TranscriptSegment.diarization_label == label,
                    # Only fill UNATTRIBUTED segments. A re-run must never clobber
                    # a human verdict (source_method 'manual'/'mixed') or an
                    # already-applied 'voice_match' — same guard the admin
                    # endpoints use (admin.py assign_segments / mark_mixed).
                    TranscriptSegment.source_method == "unknown",
                    # Moved pieces (segment repair) never get a name by voice.
                    not_repair_piece(),
                )
                .values(
                    legislator_id=legid_for_segment,
                    external_speaker_id=extid_for_segment,
                    confidence=float(sim),
                    source_method="voice_match",
                    evidence=attribution_evidence(profile_id, sim),
                )
            )

        if profiles:
            # Existing matching path; resolved operator history remains intact.
            await db.execute(
                delete(SpeakerReviewQueue).where(
                    SpeakerReviewQueue.hearing_id == hearing.id,
                    SpeakerReviewQueue.status == "pending",
                )
            )
        else:
            # No-profile retries must not erase rejections or resolved reviews.
            existing_labels = set((await db.execute(
                select(SpeakerReviewQueue.diarization_label).where(
                    SpeakerReviewQueue.hearing_id == hearing.id)
            )).scalars())
            review_rows = [r for r in review_rows if r["diarization_label"] not in existing_labels]
        if review_rows:
            await db.execute(SpeakerReviewQueue.__table__.insert(), review_rows)

        # --- Text-evidence pass (suggest + auto-attribute) --------------------
        # Runs AFTER the voice-match UPDATE + queue build, so evidence only ever
        # touches labels voice did NOT claim (auto-attribution writes only
        # source_method=='unknown' segments). Fail-isolated: any error degrades
        # to voice-only + queue.
        _settings = get_settings()
        ev_mode = _settings.evidence_pass_mode
        ev_attr_mode = _settings.evidence_attribute_mode
        if not profiles and ev_attr_mode != "off":
            # This readiness fallback must not turn unverified text evidence
            # into names merely because voice matching has been withheld.
            ev_attr_mode = "shadow"
        if (ev_mode != "off" or ev_attr_mode != "off") and unmatched_labels:
            try:
                roster: list[dict] = []
                if hearing.committee_id_ext:
                    members = await get_committee_members(hearing.committee_id_ext)
                    roster = [
                        {"id": m.get("legislator_id"), "full_name": m.get("full_name")}
                        for m in members
                        if m.get("legislator_id") and m.get("full_name")
                    ]
                if not roster:
                    roster = await get_legislators(getattr(hearing, "jurisdiction", None))
                ev_witnesses = [
                    {"name": w.name, "org": w.org, "title": w.title}
                    for w in (
                        await db.execute(
                            select(HearingWitness).where(
                                HearingWitness.hearing_id == hearing.id
                            )
                        )
                    ).scalars()
                ]
                ev_stats = await run_evidence_pass(
                    hearing,
                    db,
                    segments=segments,
                    pending_labels=set(unmatched_labels),
                    legislators=roster,
                    witnesses=ev_witnesses,
                    lexicon=load_lexicon(),
                    mode=ev_mode,
                    attribute_mode=ev_attr_mode,
                    unverified_confidence=_settings.evidence_unverified_confidence,
                )
                cur_flags = dict(hearing.post_processing_flags or {})
                cur_flags["evidence"] = ev_stats
                await db.execute(
                    update(Hearing)
                    .where(Hearing.id == hearing.id)
                    .values(post_processing_flags=cur_flags)
                )
                log.info("  evidence pass (%s): %s", ev_mode, ev_stats)
            except Exception:
                log.exception("  evidence pass failed (non-fatal) for %s", hearing.id)

        if not profiles and not skip_v1:
            await db.execute(text(
                "UPDATE hearings SET post_processing_flags = "
                "COALESCE(post_processing_flags, '{}'::jsonb) || CAST(:flags AS jsonb) WHERE id=:id"
            ), {"id": hearing.id, "flags": json.dumps({"speaker_attribution": {
                "status": "review_required", "reason": "no_trusted_profiles",
                "auto_named_labels": 0, "unattributed_labels": len(unmatched_labels),
            }})})

        # `matched` always — the matching pass is done. Hearing moves to
        # `reviewed` later when the operator drains the queue (admin action).
        await db.execute(
            update(Hearing)
            .where(Hearing.id == hearing.id)
            .values(ingest_status="matched")
        )

    # Rebuild the readability turn-cache in its OWN transaction — best-effort, so
    # a cache failure (or a not-yet-migrated table) never fails the match pass.
    try:
        async with session_scope() as db:
            await rebuild_turns_for_hearing(db, hearing.id)
    except Exception:
        log.exception("  turn rebuild failed (non-fatal)")
    await stages.record_safe(hearing.id, "matched", detail={"auto_named": matched})

    await _speaker_v2_pass(hearing)
    # Moments right after attribution, not on the next 15-minute sweep.
    _start_moments_fast_path(hearing.id)

    log.info(
        "  done — status=matched, %d auto-attributed labels, %d enqueued for review",
        matched, len(review_rows),
    )
    return "ok"


async def _segment_repair_pass(hearing: Hearing) -> None:
    """Segment boundary repair (speakers/segment_repair.py). Runs before any
    naming, in its own sessions, fail-isolated: an error leaves the transcript
    as it was. Default off."""
    settings = get_settings()
    mode = getattr(settings, "segment_repair_mode", "off")
    if mode == "off":
        return
    try:
        from .speakers.segment_repair import FLAG_KEY, run_segment_repair

        stats = await run_segment_repair(hearing, mode, model_dir=settings.segment_model_dir)
        # Later passes rewrite post_processing_flags from this in-memory copy.
        hearing.post_processing_flags = {**(hearing.post_processing_flags or {}), FLAG_KEY: stats}
        log.info("  segment_repair (%s): %s, %s pieces moved (%s words)", mode, stats.get("status"),
                 stats.get("pieces_moved"), stats.get("words_moved"))
    except Exception:
        log.exception("  segment_repair pass failed (non-fatal) for %s", hearing.id)


async def _speaker_v2_pass(hearing: Hearing) -> None:
    """Speaker-ID v2 shadow pass (speakers/v2). Runs after match + evidence, in its
    own sessions, fail-isolated: an error here never touches the existing path.
    Inputs are read in one short session; the embedding and LLM work happen
    before run_speaker_v2's first query, so no transaction idles across them."""
    settings = get_settings()
    mode = getattr(settings, "speaker_v2_mode", "off")
    if mode == "off":
        return
    replace_v1 = bool(getattr(settings, "speaker_v2_replace_v1", False))
    try:
        from .speakers.v2.run import load_inputs, run_speaker_v2

        async with session_scope() as db:
            segments, roster, witnesses = await load_inputs(hearing, db)
        async with session_scope() as db:
            stats = await run_speaker_v2(hearing, db, segments, roster, witnesses, mode, replace_v1=replace_v1)
        log.info("  speaker_v2 (%s): named %s turns (%s min) in %ss", mode,
                 stats.get("named_total_turns"), stats.get("named_total_minutes"), stats.get("seconds"))
        await stages.record_safe(
            hearing.id, "speaker_v2_done",
            detail={"mode": mode, "named_turns": stats.get("named_total_turns")},
        )
    except Exception:
        log.exception("  speaker_v2 pass failed (non-fatal) for %s", hearing.id)


# Fast-path moments tasks in flight, held so they are not garbage collected.
_fast_path_tasks: set[asyncio.Task] = set()


async def _moments_fast_path_job(hearing_id: uuid.UUID) -> None:
    try:
        result = await run_moments_fast_path(hearing_id)
        if result.considered or result.notes:
            log.info("  moments fast path %s: %s %s", hearing_id, result.as_dict(), result.notes)
    except Exception:
        log.exception("moments fast path failed (non-fatal) for %s", hearing_id)


def _start_moments_fast_path(hearing_id: uuid.UUID) -> asyncio.Task | None:
    """Moments for one hearing in the background, so matching never waits on a
    model call. Skipped when the AI pass or the fast path is off."""
    if not (AI_CONTENT_ENABLED and MOMENTS_FAST_PATH):
        return None
    task = asyncio.create_task(_moments_fast_path_job(hearing_id))
    _fast_path_tasks.add(task)
    task.add_done_callback(_fast_path_tasks.discard)
    return task


_last_v2_resume_monotonic: float | None = None


async def _speaker_v2_resume_pass() -> None:
    """Trickle loop: find matched hearings whose v2 naming never finished
    (speakers/v2/resume.py) and re-run the v2 pass on the newest one. Runs at
    boot and at most once per SPEAKER_V2_RESUME_INTERVAL_SECONDS. The try is
    counted before the run, so a hearing that keeps failing stops after
    resume.MAX_TRIES. Fail-isolated like every trickle pass."""
    global _last_v2_resume_monotonic
    settings = get_settings()
    mode = getattr(settings, "speaker_v2_mode", "off")
    since = getattr(settings, "speaker_v2_resume_since", "")
    if mode == "off" or not since:
        return
    now = time.monotonic()
    if _last_v2_resume_monotonic is not None and now - _last_v2_resume_monotonic < SPEAKER_V2_RESUME_INTERVAL_SECONDS:
        return
    first = _last_v2_resume_monotonic is None
    _last_v2_resume_monotonic = now
    try:
        from .speakers.v2.resume import MAX_TRIES, find_unfinished, record_try

        async with session_scope() as db:
            found = await find_unfinished(db, mode, date.fromisoformat(since))
        todo = [f for f in found if f[2] < MAX_TRIES]
        if found or first:
            log.info("  speaker_v2 resume: %d unfinished (%d with tries left)", len(found), len(todo))
        if not todo:
            return
        hid, written, tries = todo[0]
        async with session_scope() as db:
            await record_try(db, hid, written, tries + 1)
            hearing = (await db.execute(select(Hearing).where(Hearing.id == hid))).scalar_one()
        log.info("  speaker_v2 resume: re-running %s (try %d)", hid, tries + 1)
        await _speaker_v2_pass(hearing)
    except Exception:
        log.exception("speaker_v2 resume sweep failed (non-fatal)")


def _build_review_row(
    hearing: Hearing,
    diarization_label: str,
    label_segments: list[TranscriptSegment],
    label_centroid: list[float],
    label_embeddings: list[list[float]],
    profiles: list[tuple[uuid.UUID, list[float]]],
) -> dict:
    """Shape a `speaker_review_queue` row dict for one unmatched label.

    `label_embeddings` is the per-clip ECAPA output (up to ~10 192-dim
    vectors) the worker already computed. Persisting it lets confirm-time
    enroll into voice_enrollment_clips without re-downloading audio.
    """
    label_segments = sorted(label_segments, key=lambda s: s.idx)
    excerpt = " ".join(s.text for s in label_segments[:3])[:1000] if label_segments else None
    clip_start_ms = label_segments[0].start_ms if label_segments else None
    clip_end_ms = label_segments[-1].end_ms if label_segments else None
    total_duration_ms = sum(s.end_ms - s.start_ms for s in label_segments) if label_segments else None
    # Candidate ids are voice_profile_ids after alembic 0006. Field name
    # kept on the Match dataclass historically; renaming the dataclass is
    # a much bigger blast radius for no behavioral gain.
    candidates = [
        {"voice_profile_id": str(m.legislator_id), "similarity": round(m.similarity, 4)}
        for m in (top_matches(label_centroid, profiles, n=3) if profiles else [])
    ]
    return {
        "hearing_id": hearing.id,
        "diarization_label": diarization_label,
        "transcript_excerpt": excerpt,
        "candidates": candidates,
        "clip_url": hearing.audio_url,
        "clip_start_ms": clip_start_ms,
        "clip_end_ms": clip_end_ms,
        "utterance_count": len(label_segments),
        "total_duration_ms": total_duration_ms,
        "embeddings": label_embeddings,
        "status": "pending",
    }


# ---------------------------------------------------------------------------
# Post-transcription passes (shared hook — W1 dedup-flag, W2 witnesses, …)
# ---------------------------------------------------------------------------


async def _dedup_flag_pass(hearing: Hearing, db: AsyncSession) -> dict:
    """W1 — conservative duplicate-recording detector. FLAGS, never deletes.

    Loads the hearing's persisted segments, scores 2nd-half-replays-1st-half via
    the pure ``detect_doubling`` detector, and on a flag records an advisory note
    in ``ingest_error`` (non-fatal) + a structured result in ``post_processing_flags``.
    It does NOT truncate or delete anything — some doubles may be real two-chamber
    sessions, so trimming is a deliberate human/operator step (sweep-results caveat).
    """
    segments = await load_segments(db, hearing.id)
    seg_dicts = [
        {"text": s.text, "start_ms": s.start_ms, "end_ms": s.end_ms}
        for s in segments
    ]
    result = detect_doubling(seg_dicts)
    flag: dict = {"score": result.score, "flagged": result.flagged}
    if result.duplicated_span_ms is not None:
        flag["duplicated_span_ms"] = list(result.duplicated_span_ms)
    if result.content_boundary_ms is not None:
        flag["content_boundary_ms"] = result.content_boundary_ms
    if result.flagged:
        note = (
            f"dedup: possible doubled recording "
            f"(2nd-half replay={result.score:.2f} >= {result.threshold}); "
            f"FLAGGED for review, not trimmed"
        )
        log.warning("  %s [%s]", note, hearing.id)
        await db.execute(
            update(Hearing)
            .where(Hearing.id == hearing.id)
            .values(ingest_error=note[:500])
        )
    else:
        log.info(
            "  dedup: clean (2nd-half replay=%.2f) [%s]", result.score, hearing.id
        )
    return flag


async def run_post_transcription_passes(hearing: Hearing, db: AsyncSession) -> dict:
    """Orchestrate the additive post-transcription passes for one hearing.

    Gated by ``hearing.post_processing_flags``: a pass already marked done is
    skipped, making the hook idempotent on re-ingest. Order matches the plan's
    cross-cutting architecture:

        dedup_flag  →  capture_witnesses  →  [entity_correct]  →  [chapter]

    The last two are placeholders for the next phase. Every pass is individually
    guarded — a failure in one pass logs and is swallowed so it never breaks
    ingest (the existing transcription behavior is unchanged). Returns the merged
    flags dict; the caller persists it alongside the ``transcribing`` status write.

    Does NOT commit — the caller owns the transaction boundary.
    """
    flags: dict = dict(hearing.post_processing_flags or {})

    # --- W1: conservative dup FLAGGER -----------------------------------
    if not flags.get("dedup_checked"):
        try:
            flags["dedup_result"] = await _dedup_flag_pass(hearing, db)
            flags["dedup_checked"] = True
        except Exception:
            log.exception("  dedup pass failed for %s", hearing.id)

    # --- W2: SLIQ witness capture ---------------------------------------
    if not flags.get("witnesses_captured"):
        try:
            count = await capture_witnesses(hearing, db)
            flags["witnesses_captured"] = True
            flags["witness_count"] = count
        except Exception:
            log.exception("  witness capture failed for %s", hearing.id)

    # --- W3: entity correction (DB-resolved proper-noun fixes) ----------
    # Runs after witnesses so the clerk witness rows are a Tier-A correction
    # source. Only DB/lexicon-resolved fixes auto-apply; the rest are queued.
    if not flags.get("entities_corrected"):
        try:
            flags["entity_stats"] = await apply_corrections(hearing, db)
            flags["entities_corrected"] = True
        except Exception:
            log.exception("  entity correction failed for %s", hearing.id)

    # --- W4: LLM topic chaptering (Sonnet 4.6 default, Opus escalation) --
    # Runs last so chapter titles use entity-corrected names. Skips when no LLM
    # key is configured; on any failure the consumer falls back to the SLIQ agenda.
    if not flags.get("chapters_populated"):
        try:
            count = await chapter_hearing(hearing, db)
            if count:
                flags["chapters_populated"] = True
                flags["chapter_count"] = count
        except Exception:
            log.exception("  chaptering failed for %s", hearing.id)

    return flags


# ---------------------------------------------------------------------------
# Transcription queue: job timeout, account-block cool-off, bounded concurrency
# ---------------------------------------------------------------------------

# post_processing_flags key holding per-job bookkeeping, e.g.
# {"submitted_at": "<iso>", "timeouts": 1, "last_timeout": "in_progress"}.
# No migration needed; reset-for-redownload clears it with the other flags.
JOB_FLAG = "assemblyai_job"

# Process-local cool-off after an account-level refusal (billing/auth/quota).
# Resets on restart, which just means one early retry.
_aai_blocked_until_monotonic: float | None = None


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _parse_ts(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value)
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _with_job(hearing: Hearing, job: dict) -> dict:
    return {**(hearing.post_processing_flags or {}), JOB_FLAG: job}


def assemblyai_blocked() -> bool:
    return (
        _aai_blocked_until_monotonic is not None
        and time.monotonic() < _aai_blocked_until_monotonic
    )


def _enter_assemblyai_block(exc: AssemblyAIBlockedError) -> None:
    """Start a submission cool-off. Logs ONE error line per window, naming the
    cause; repeat refusals inside the window stay quiet. The message carries
    only a status code and reason token (never a provider body or key)."""
    global _aai_blocked_until_monotonic
    if assemblyai_blocked():
        return
    minutes = get_settings().assemblyai_block_cooloff_minutes
    _aai_blocked_until_monotonic = time.monotonic() + minutes * 60
    log.error(
        "%s: AssemblyAI refused the account (%s). Pausing new submissions for "
        "%d min; hearings stay 'downloaded' and resume automatically.",
        exc.cause, exc, minutes,
    )


async def _expire_job(hearing: Hearing, job: dict, reason: str) -> str:
    """Release a job that will not finish. Re-submit it (clear the transcript id)
    up to `assemblyai_timeout_resubmits` times, then mark the hearing failed with
    a retryable `assemblyai_timeout:` error. On failure the counter is reset so a
    manual /internal/retry-failed gets a fresh re-submit allowance."""
    settings = get_settings()
    tid = hearing.assemblyai_transcript_id
    timeouts = int(job.get("timeouts") or 0)
    if timeouts < settings.assemblyai_timeout_resubmits:
        new_job = {"timeouts": timeouts + 1, "last_timeout": reason}
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(
                    assemblyai_transcript_id=None,
                    post_processing_flags=_with_job(hearing, new_job),
                )
            )
        log.warning("  AssemblyAI job %s released (%s); will re-submit", tid, reason)
        return "resubmit"
    async with session_scope() as db:
        await db.execute(
            update(Hearing)
            .where(Hearing.id == hearing.id)
            .values(
                ingest_status="failed",
                ingest_error=(
                    f"assemblyai_timeout: job {tid} {reason} after "
                    f"{timeouts} re-submit(s); retry via /internal/retry-failed"
                )[:500],
                post_processing_flags=_with_job(
                    hearing, {"timeouts": 0, "last_timeout": reason}
                ),
            )
        )
    log.warning("  AssemblyAI job %s timed out (%s); marked failed (retryable)", tid, reason)
    return "timed_out"


async def _expire_job_if_overdue(hearing: Hearing, job: dict, outcome: str) -> str:
    submitted_at = _parse_ts(job.get("submitted_at"))
    limit_s = get_settings().assemblyai_job_timeout_minutes * 60
    if submitted_at is not None and (_utcnow() - submitted_at).total_seconds() > limit_s:
        return await _expire_job(hearing, job, outcome)
    return outcome


def _webhook_kwargs(settings) -> dict:
    """The completion webhook for a new AssemblyAI job, when one is configured
    (api/assemblyai_webhook.py). Empty otherwise: the 60 s poll alone."""
    url = getattr(settings, "assemblyai_webhook_url", "") or ""
    secret = getattr(settings, "assemblyai_webhook_secret", "") or ""
    if not (url.startswith("https://") and secret):
        return {}
    return {"webhook_url": url, "webhook_secret": secret}


async def transcribe_one_hearing(hearing: Hearing) -> str:
    """Submit-or-poll AssemblyAI for a `downloaded` hearing.

    First call submits, persists transcript_id, leaves status=downloaded.
    Subsequent calls poll the same transcript_id; on completion, writes
    segments and advances to status=transcribing.
    """
    settings = get_settings()
    log.info("→ transcribe %s (%s)", hearing.arkleg_hearing_id, hearing.id)
    if not hearing.audio_url:
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(ingest_status="failed", ingest_error="audio_missing: no audio_url")
            )
        return "no_audio"

    try:
        client = AssemblyAIClient(settings.assemblyai_api_key)
    except AssemblyAIBlockedError as exc:
        _enter_assemblyai_block(exc)
        return "blocked"

    if hearing.assemblyai_transcript_id is None:
        speech_model = (
            getattr(settings, "assemblyai_speech_model", None) or DEFAULT_SPEECH_MODEL
        ).strip() or DEFAULT_SPEECH_MODEL
        # Custom vocabulary (Stage 0 context pack, else committee members /
        # full roster + AR procedure phrases) so the ASR gets those exact
        # tokens right at the source. Best-effort: any roster fetch failure
        # degrades to no boost and never blocks submission.
        word_boost: list[str] = []
        if settings.assemblyai_word_boost:
            try:
                terms = await get_context_keyterms(getattr(hearing, "platform_scheduled_meeting_id", None))
                names: list[str] = []
                if not terms and hearing.jurisdiction != LOCAL_JURISDICTION and hearing.committee_id_ext:
                    members = await get_committee_members(hearing.committee_id_ext)
                    names = [n for m in members if (n := m.get("full_name"))]
                if not terms and not names and hearing.jurisdiction != LOCAL_JURISDICTION:
                    roster = await get_legislators(getattr(hearing, "jurisdiction", None))
                    names = [n for r in roster if (n := r.get("full_name"))]
                fallback_limit = MAX_WORD_BOOST if speech_model == "universal-2" else MAX_CONTEXT_KEYTERMS
                word_boost = terms or build_word_boost(names, limit=fallback_limit)
                log.info("  word_boost: %d terms (model=%s)", len(word_boost), speech_model)
            except Exception:
                log.exception("  word_boost assembly failed; submitting without it")
                word_boost = []
        submit_kwargs = _webhook_kwargs(settings)
        if speech_model != DEFAULT_SPEECH_MODEL:
            submit_kwargs["speech_model"] = speech_model
        try:
            tid = await client.submit(
                hearing.audio_url, word_boost=word_boost or None, **submit_kwargs
            )
        except AssemblyAIBlockedError as exc:
            # Account-level refusal (billing/auth/quota): the hearing is fine.
            # Leave it `downloaded` and pause new submissions for a cool-off.
            _enter_assemblyai_block(exc)
            return "blocked"
        except (httpx.HTTPError, AssemblyAIError) as exc:
            async with session_scope() as db:
                await db.execute(
                    update(Hearing)
                    .where(Hearing.id == hearing.id)
                    .values(
                        ingest_status="failed",
                        ingest_error=f"assemblyai_submit: {exc}"[:500],
                    )
                )
            return "submit_failed"
        effective_model = getattr(client, "last_submit_model", None) or speech_model
        degraded = list(getattr(client, "last_submit_degraded", None) or ())
        job = dict((hearing.post_processing_flags or {}).get(JOB_FLAG) or {})
        job["submitted_at"] = _utcnow().isoformat()
        job["speech_model"] = effective_model
        if degraded:
            job["degraded"] = degraded
        else:
            job.pop("degraded", None)
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(
                    assemblyai_transcript_id=tid,
                    post_processing_flags=_with_job(hearing, job),
                )
            )
        if degraded:
            log.info(
                "  submitted (%s, degraded=%s), will poll next cycle",
                effective_model,
                ",".join(degraded),
            )
        else:
            log.info("  submitted (%s), will poll next cycle", effective_model)
        return "submitted"

    # Poll existing transcript. Every non-terminal outcome (still queued, poll
    # error, unknown status) goes through the job timeout so a stuck job frees
    # its slot instead of holding the queue forever.
    job = dict((hearing.post_processing_flags or {}).get(JOB_FLAG) or {})
    if _parse_ts(job.get("submitted_at")) is None:
        # Submitted before submit times were recorded: start the clock now.
        job["submitted_at"] = _utcnow().isoformat()
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(post_processing_flags=_with_job(hearing, job))
            )
    try:
        data = await client.fetch(hearing.assemblyai_transcript_id)
    except AssemblyAIBlockedError as exc:
        _enter_assemblyai_block(exc)
        return "blocked"
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return await _expire_job(hearing, job, "job_not_found")
        log.warning("  poll failed: HTTP %s", exc.response.status_code)
        return await _expire_job_if_overdue(hearing, job, "poll_error")
    except httpx.HTTPError as exc:
        log.warning("  poll failed: %s", type(exc).__name__)
        return await _expire_job_if_overdue(hearing, job, "poll_error")

    status = data.get("status")
    if status in ("queued", "processing"):
        log.info("  AssemblyAI status=%s; leaving for next cycle", status)
        return await _expire_job_if_overdue(hearing, job, "in_progress")
    block_cause = (
        classify_account_block(None, data.get("error")) if status == "error" else None
    )
    if block_cause is not None:
        # The job died on an account problem, not the audio: clear it so the
        # hearing is re-submitted once the cool-off ends.
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(assemblyai_transcript_id=None)
            )
        _enter_assemblyai_block(
            AssemblyAIBlockedError(f"transcript error; reason={block_cause}", cause=block_cause)
        )
        return "blocked"
    if status == "error":
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(
                    ingest_status="failed",
                    ingest_error=f"assemblyai: {data.get('error')}"[:500],
                )
            )
        return "transcript_failed"
    if status != "completed":
        log.warning("  unexpected status %r", status)
        return await _expire_job_if_overdue(hearing, job, "unknown_status")

    # Completed — persist segments
    utterances = data.get("utterances") or []
    if not utterances:
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(
                    ingest_status="failed",
                    ingest_error="assemblyai: completed but no utterances",
                )
            )
        return "no_utterances"

    segments = utterances_to_segments(utterances)
    audio_duration = data.get("audio_duration") or 0
    duration_ms = int(audio_duration * 1000) if audio_duration else None

    async with session_scope() as db:
        # Replace any prior segments for safety (idempotent re-run)
        from sqlalchemy import delete as sa_delete

        await db.execute(sa_delete(TranscriptSegment).where(TranscriptSegment.hearing_id == hearing.id))
        if segments:
            await db.execute(
                TranscriptSegment.__table__.insert(),
                [{"hearing_id": hearing.id, **seg} for seg in segments],
            )
        # These segments replace any provisional live-capture ones (live_provisional.py).
        model_used = data.get("speech_model_used") or job.get("speech_model")
        if model_used:
            job["speech_model_used"] = model_used
            hearing.post_processing_flags = _with_job(hearing, job)
        hearing.post_processing_flags = without_marker(hearing.post_processing_flags)
        values: dict = {"ingest_status": "transcribing", "post_processing_flags": hearing.post_processing_flags}
        if duration_ms is not None:
            values["duration_ms"] = duration_ms
        await db.execute(update(Hearing).where(Hearing.id == hearing.id).values(**values))

        # Post-transcription passes run in the SAME transaction as the status
        # write — fully guarded so a pass failure never breaks ingest. The
        # segments are now persisted, so dedup/witnesses read them within this
        # session. A top-level guard keeps even an orchestrator-level error from
        # rolling back the transcription itself.
        try:
            flags = await run_post_transcription_passes(hearing, db)
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(post_processing_flags=flags)
            )
        except Exception:
            log.exception("  post-transcription passes failed for %s", hearing.id)
        await stages.record(db, hearing.id, "transcript_ready", detail={"source": "assemblyai"})

    log.info("  transcribed %d segments → status=transcribing", len(segments))
    return "transcribed"


_last_rematch_monotonic: float | None = None


async def _rematch_pass() -> None:
    """Trickle loop — re-match the pending backlog against the CURRENT voice
    profiles and auto-attribute any label that now matches a legislator (with the
    runner-up margin gate + human-work guards in rematch_pending). This is how
    profiles enrolled via cluster review retroactively improve already-matched
    hearings without re-downloading audio. Runs at startup and at most once per
    REMATCH_INTERVAL_SECONDS, NOT per confirm or idle poll. Fully guarded so a
    failure never stalls ingest; kill via WORKER_REMATCH_ENABLED=0.
    """
    global _last_rematch_monotonic
    if not REMATCH_ENABLED or not get_settings().v1_write_names:
        return
    now = time.monotonic()
    if (
        _last_rematch_monotonic is not None
        and now - _last_rematch_monotonic < REMATCH_INTERVAL_SECONDS
    ):
        return
    # Throttle attempts, including failures, to avoid hammering an unhealthy DB.
    # Process-local state resets on restart; the durable pending queue is untouched.
    _last_rematch_monotonic = now
    try:
        stats = await rematch_pending(dry_run=False)
        if stats.get("resolved"):
            log.info("  trickle re-match: %s", stats)
    except Exception:
        log.exception("trickle re-match pass failed (non-fatal)")


_last_relink_monotonic: float | None = None


async def _relink_pass() -> None:
    """Trickle loop — re-resolve `platform_scheduled_meeting_id` for unlinked
    hearings via `relink_unlinked` (same fail-safe matcher as ingest + the
    backfill: unique match or stays NULL). This is the self-healing path for
    hearings the VPS ingested without a slug and for the ordering race where
    the platform ingester lands a meeting after its recording. Throttled to
    RELINK_INTERVAL_SECONDS so the read-only platform-api fan-out doesn't run
    every poll cycle. Fully guarded; kill via WORKER_RELINK_ENABLED=0.
    """
    global _last_relink_monotonic
    if not RELINK_ENABLED:
        return
    now = time.monotonic()
    if (
        _last_relink_monotonic is not None
        and now - _last_relink_monotonic < RELINK_INTERVAL_SECONDS
    ):
        return
    _last_relink_monotonic = now
    try:
        counters = await relink_unlinked()
        if counters["linked"] or counters["slug_only"]:
            log.info("  relink sweep: %s", counters)
    except Exception:  # never let the relink pass break the worker
        log.exception("relink sweep failed (non-fatal)")


_last_framing_monotonic: float | None = None


async def _framing_pass() -> None:
    """Trickle loop — frame pending clip-feed moments (V1 static smart crop).
    The verified-speaker gate short-circuits for free; only bar-clearing
    moments cost a video-span download + face detection. Fully guarded; kill
    via WORKER_FRAMING_ENABLED=0."""
    global _last_framing_monotonic
    if not FRAMING_ENABLED:
        return
    now = time.monotonic()
    if (
        _last_framing_monotonic is not None
        and now - _last_framing_monotonic < FRAMING_INTERVAL_SECONDS
    ):
        return
    _last_framing_monotonic = now
    try:
        counters = await frame_pending_moments(batch=FRAMING_BATCH)
        if counters["framed"] or counters["letterbox"] or counters["failed"]:
            log.info("  framing sweep: %s", counters)
    except Exception:
        log.exception("framing sweep failed (non-fatal)")


_last_ai_content_monotonic: float | None = None
_ai_content_task: asyncio.Task | None = None


async def _ai_content_job() -> None:
    try:
        if await run_due_handoff_check():
            log.info("  moments hand-off check recorded")
    except Exception:
        log.exception("moments hand-off check failed (non-fatal)")
    try:
        result = await run_ai_content_sweep(AI_CONTENT_BATCH)
        if result.considered or result.notes:
            log.info("  ai content sweep: %s %s", result.as_dict(), result.notes)
    except Exception:
        log.exception("ai content sweep failed (non-fatal)")


async def _ai_content_pass() -> None:
    """Trickle loop: moments and cited recaps for finished hearings, plus the
    daily moments hand-off check. One background task at a time."""
    global _last_ai_content_monotonic, _ai_content_task
    if not AI_CONTENT_ENABLED:
        return
    if _ai_content_task is not None and not _ai_content_task.done():
        return
    now = time.monotonic()
    if (
        _last_ai_content_monotonic is not None
        and now - _last_ai_content_monotonic < AI_CONTENT_INTERVAL_SECONDS
    ):
        return
    _last_ai_content_monotonic = now
    _ai_content_task = asyncio.create_task(_ai_content_job())


# Outcomes after which the job still occupies an AssemblyAI slot.
_STILL_RUNNING = frozenset({"in_progress", "poll_error", "unknown_status", "blocked"})


async def _guarded_transcribe(hearing: Hearing) -> str:
    try:
        return await transcribe_one_hearing(hearing)
    except Exception as exc:
        log.exception("transcribe failed: %s", hearing.arkleg_hearing_id)
        async with session_scope() as db:
            await db.execute(
                update(Hearing)
                .where(Hearing.id == hearing.id)
                .values(
                    ingest_status="failed",
                    ingest_error=f"{type(exc).__name__}: {exc}"[:500],
                )
            )
        return "error"


async def transcription_leg() -> list[str]:
    """Poll every in-flight AssemblyAI job once, then fill free slots (up to
    `assemblyai_max_inflight`) with the oldest unsubmitted hearings. One stuck
    or slow job holds only its own slot, and only until the job timeout.
    New submissions are skipped during an account-block cool-off; polling
    continues so finished jobs still land."""
    outcomes: list[str] = []
    async with session_scope() as db:
        in_flight = await load_inflight_transcriptions(db)
    still_running = 0
    for hearing in in_flight:
        outcome = await _guarded_transcribe(hearing)
        outcomes.append(outcome)
        still_running += outcome in _STILL_RUNNING
    free = get_settings().assemblyai_max_inflight - still_running
    if free <= 0 or assemblyai_blocked():
        return outcomes
    async with session_scope() as db:
        fresh = await load_unsubmitted_hearings(db, free)
    for hearing in fresh:
        if assemblyai_blocked():
            break  # a submit in this batch just hit an account block
        outcomes.append(await _guarded_transcribe(hearing))
    return outcomes


async def poll_once() -> None:
    """One cycle: the transcription leg (poll in-flight jobs, submit into free
    slots), then up to PROCESS_BATCH transcribing hearings through matching,
    then the throttled trickle passes. Transcription runs first so a job that
    just completed is matched in the same cycle.
    """
    try:
        await transcription_leg()
    except Exception:
        log.exception("transcription leg failed")

    for _ in range(PROCESS_BATCH):
        # Matching leg
        async with session_scope() as db:
            transcribing = await load_hearing_by_status(db, ["transcribing"])
        if transcribing is None:
            break  # nothing to do this cycle
        try:
            await process_one_hearing(transcribing)
        except Exception as exc:
            log.exception("hearing failed: %s", transcribing.arkleg_hearing_id)
            async with session_scope() as db:
                await db.execute(
                    update(Hearing)
                    .where(Hearing.id == transcribing.id)
                    .values(
                        ingest_status="failed",
                        ingest_error=f"{type(exc).__name__}: {exc}"[:500],
                    )
                )

    # Periodic backlog re-match (internally throttled). New labels and profile
    # updates remain eligible at the next sweep; normal ingest is not delayed.
    await _rematch_pass()
    # Speaker naming a restart cut off (throttled internally).
    await _speaker_v2_resume_pass()
    # Platform-link self-heal (throttled internally to RELINK_INTERVAL_SECONDS).
    await _relink_pass()
    # Clip framing sweep (throttled internally to FRAMING_INTERVAL_SECONDS).
    await _framing_pass()
    # Moments + cited recaps (throttled internally, runs in the background).
    await _ai_content_pass()


async def run_forever() -> None:
    stop = asyncio.Event()

    def _signal_handler() -> None:
        log.info("shutdown signal received")
        stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _signal_handler)

    log.info("media worker started — poll interval %ds", POLL_INTERVAL_SECONDS)
    while not stop.is_set():
        cycle_started = _utcnow()
        try:
            await poll_once()
        except Exception:
            log.exception("poll_once failed")
        await _wait_for_next_cycle(stop, cycle_started)
    log.info("media worker stopped")


# How often the idle worker checks for an AssemblyAI completion webhook.
WEBHOOK_CHECK_SECONDS = max(1, int(os.environ.get("WORKER_WEBHOOK_CHECK_INTERVAL", "5")))


async def webhook_waiting(since: datetime) -> bool:
    """A job AssemblyAI says finished (api/assemblyai_webhook.py) after `since`,
    on a hearing still waiting for its transcript."""
    async with session_scope() as db:
        return bool(
            (
                await db.execute(
                    text(
                        "SELECT EXISTS (SELECT 1 FROM hearings WHERE ingest_status = 'downloaded' "
                        "AND assemblyai_transcript_id IS NOT NULL "
                        "AND (post_processing_flags->'assemblyai_job'->>'webhook_at')::timestamptz > :since)"
                    ),
                    {"since": since},
                )
            ).scalar()
        )


async def _wait_for_next_cycle(stop: asyncio.Event, cycle_started: datetime) -> None:
    """Sleep until the next poll, waking early for a completion webhook. The
    full interval stays the fallback, so a lost webhook costs one cycle."""
    deadline = time.monotonic() + POLL_INTERVAL_SECONDS
    while not stop.is_set():
        left = deadline - time.monotonic()
        if left <= 0:
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=min(WEBHOOK_CHECK_SECONDS, left))
            return
        except TimeoutError:
            pass
        try:
            if await webhook_waiting(cycle_started):
                log.info("assemblyai webhook: polling now")
                return
        except Exception:
            log.exception("webhook check failed")


def main() -> None:
    asyncio.run(run_forever())


if __name__ == "__main__":
    main()
