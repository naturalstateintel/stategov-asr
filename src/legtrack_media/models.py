"""Media-module schema.

Owns hearing video refs, transcript segments, voice profiles,
enrollment clips, the speaker review queue, and confirmation audit
log. Never references platform tables by FK — joins are by platform
UUID with no DB-level integrity check (per module isolation rule).
"""

from __future__ import annotations

import uuid
from datetime import date as date_t
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION, JSONB, REAL, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def _created_at() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


def _updated_at() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


# ---------------------------------------------------------------------------
# Hearings
# ---------------------------------------------------------------------------

INGEST_STATUS_VALUES = (
    "pending",
    "downloading",
    "downloaded",
    "transcribing",
    "matched",
    "reviewed",
    "failed",
    # Live capture text published before the archive lands (live_provisional.py). No
    # worker or handoff queue takes it; the ready endpoint adopts the row.
    "provisional",
)


# Jurisdiction for city, county and school-board meetings sent in by The Docket
# (platform-api docket/video.py). Their speakers are not legislators, so the
# worker never voice-matches them against legislator profiles, and the public
# reads (which default to 'AR') never list them.
LOCAL_JURISDICTION = "LOCAL"


class Hearing(Base):
    __tablename__ = "hearings"

    id: Mapped[uuid.UUID] = _uuid_pk()
    # Mirror of platform's scheduled_meetings.id when we can link; NULL until
    # discovery resolves it. Joins to platform are app-level, not DB-level.
    platform_scheduled_meeting_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True, index=True
    )
    # ArkLeg-side identifiers for provenance even when platform link is missing
    arkleg_hearing_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, unique=True, index=True
    )
    # Deterministic `(date, alias-resolved committee)` slug shared with
    # platform's scheduled_meetings.arkleg_hearing_slug. Set by /internal/
    # hearings/ready when the VPS sends it; once set, used to look up
    # platform_scheduled_meeting_id. Indexed by migration 0004.
    arkleg_hearing_slug: Mapped[str | None] = mapped_column(Text, nullable=True)
    committee_id_ext: Mapped[str | None] = mapped_column(String(128), nullable=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    date: Mapped[date_t | None] = mapped_column(Date, nullable=True)

    video_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    audio_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    ingest_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default="pending",
    )
    ingest_status_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    ingest_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    assemblyai_transcript_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True
    )
    # Arkansas SLIQ PowerBrowserV2 numeric content id (e.g. "31418"), parsed at
    # ingest from the PowerBrowser URL. Lets the product app deterministically map a
    # hearing to its live SLIQ feed (live status + agenda timeline / chapters).
    sliq_content_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Two-letter state scope (e.g. 'AR', 'MS'). server_default 'AR' so every
    # existing row + the AR VPS worker (which never sends it) stay 'AR' with no
    # code change; the MS YouTube worker sends 'MS'. Mirrors platform-api's
    # migration 0025. Lets the read APIs scope media by state once wired.
    jurisdiction: Mapped[str] = mapped_column(
        String(8), nullable=False, server_default="AR", index=True
    )

    # Idempotency gate for run_post_transcription_passes (W1-W4). Each pass marks
    # itself done here so a re-ingest skips already-completed work, e.g.
    # {"dedup_checked": true, "witnesses_captured": true, ...}. Added in 0009.
    post_processing_flags: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=sql_text("'{}'::jsonb")
    )

    # Legacy uncited AI summary, written by the old app through the admin
    # endpoint. RETIRED: never served (specs/core-ai-content.md). The cited
    # recap lives in hearing_recaps. Added in 0017.
    summary_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary_generated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Duplicate-hearing supersede marker (0021). The VPS emits inconsistent
    # arkleg_hearing_id slugs for one physical hearing, so the upsert can insert
    # a second row; the loser gets this pointer to the canonical row and every
    # public read filters IS NULL. App-level self-reference, no hard FK (module
    # habit: joins are app-level). NULL = canonical/visible.
    superseded_by_hearing_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )

    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = _updated_at()

    __table_args__ = (
        CheckConstraint(
            "ingest_status IN ("
            + ", ".join(f"'{v}'" for v in INGEST_STATUS_VALUES)
            + ")",
            name="hearings_ingest_status_check",
        ),
        Index("hearings_status_idx", "ingest_status", "ingest_status_at"),
        Index("hearings_sliq_content_id_idx", "sliq_content_id"),
        Index(
            "hearings_superseded_by_idx",
            "superseded_by_hearing_id",
            postgresql_where=sql_text("superseded_by_hearing_id IS NOT NULL"),
        ),
    )


# ---------------------------------------------------------------------------
# Hearing witnesses (SLIQ clerk child agenda nodes)
# ---------------------------------------------------------------------------


class HearingWitness(Base):
    """A registered witness / sub-report row captured from SLIQ GetNewData.

    These are the CHILD agenda nodes (``parentKey != '-1'``) the chapter parse
    filters out — clerk-typed ``"- Name, Title, Org"`` rows, often with their own
    ``startTime``. ``raw_text`` preserves the verbatim node text so a future
    re-parse needs no SLIQ re-fetch. Populated by ``capture_witnesses`` (W2)."""

    __tablename__ = "hearing_witnesses"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("hearings.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    org: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Offset from the chapter baseline (≈ recording start); NULL if the node had
    # no usable startTime.
    start_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    # 'sliq' = agenda capture (re-captured DELETE-then-INSERT); 'operator' =
    # tagged from the correction dialog — survives SLIQ re-captures.
    source: Mapped[str] = mapped_column(Text, nullable=False, server_default="sliq")
    agenda_position: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        Index(
            "hearing_witnesses_hearing_idx", "hearing_id", "agenda_position"
        ),
    )


# ---------------------------------------------------------------------------
# Hearing chapters (LLM / SLIQ topic timeline) — spine for W4
# ---------------------------------------------------------------------------

CHAPTER_SOURCE_VALUES = ("llm", "sliq", "manual")


class HearingChapter(Base):
    """A topic chapter for a recorded hearing. Spine created now (0009);
    populated by the LLM chaptering pass (W4) in a later phase. ``rationale`` is
    server-side only and never user-facing."""

    __tablename__ = "hearing_chapters"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("hearings.id", ondelete="CASCADE"),
        nullable=False,
    )
    idx: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    bill: Mapped[str | None] = mapped_column(Text, nullable=True)
    offset_s: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="llm"
    )
    model: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        Index("hearing_chapters_hearing_idx", "hearing_id"),
        Index(
            "hearing_chapters_hearing_idx_uq",
            "hearing_id",
            "idx",
            unique=True,
        ),
    )


# ---------------------------------------------------------------------------
# Hearing moments (clip feed) — ranked notable moments, generated elsewhere
# ---------------------------------------------------------------------------

# Why a moment earned a place in the feed (specs/clip-feed.md: relevance, never
# conflict): a bill discussed, a disposition (vote/do-pass/held), a legislator's
# remarks, substantive witness testimony, or other notable proceeding.
MOMENT_KIND_VALUES = (
    "bill_discussion",
    "disposition",
    "member_remarks",
    "testimony",
    "other",
)

MOMENT_DISPOSITION_VALUES = ("passed", "failed", "held", "no-vote")


class HearingMoment(Base):
    """A ranked notable moment inside a recorded hearing — the clip-feed
    artifact (specs/clip-feed.md). Generated by the core pass in
    ``ai_content/`` (``source='core'``) since 2026-10-26; older rows came from
    the legacy app through the admin write endpoint (``source='legacy'``).

    Trust contract (enforced by the generator, stored here verbatim):
      * ``title`` is neutral and descriptive, never characterized.
      * ``quote`` is rebuilt from the REAL transcript-segment text of
        ``seg_start_idx..seg_end_idx`` — the deterministic citation gate; a
        moment whose quote can't be tied to real segments is never written.
      * ``legislator_id``/``external_speaker_id`` are set ONLY when speaker
        identification clears the confidence bar; both NULL = unidentified.
    ``why`` is server-side rationale, never user-facing (mirrors
    ``hearing_chapters.rationale``)."""

    __tablename__ = "hearing_moments"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("hearings.id", ondelete="CASCADE"),
        nullable=False,
    )
    idx: Mapped[int] = mapped_column(Integer, nullable=False)

    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    # Transcript-segment span (transcript_segments.idx, inclusive) the moment
    # was built from — the citation anchor that ties it to the real record.
    seg_start_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    seg_end_idx: Mapped[int] = mapped_column(Integer, nullable=False)

    title: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(String(24), nullable=False, server_default="other")
    # Bill token as spoken/chaptered (e.g. 'HB1004'); same convention as
    # hearing_chapters.bill. NULL when the moment isn't tied to one bill.
    bill: Mapped[str | None] = mapped_column(Text, nullable=True)
    disposition: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # Verbatim excerpt from the moment's segments (the on-card caption seed).
    quote: Mapped[str] = mapped_column(Text, nullable=False)

    # Primary speaker of the moment — at most one id set, mirroring
    # transcript_segments. Both NULL = the verified-speaker gate held the name
    # back (render "Unidentified", never guess).
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    external_speaker_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    speaker_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_method: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="unknown"
    )

    # Intrinsic notability 0..1 (relevance-ranked, never outrage-ranked). The
    # app's feed assembler layers watchlist scoping on top of this.
    score: Mapped[float] = mapped_column(Float, nullable=False, server_default="0")
    why: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # V1 static 9x16 framing (specs/clip-feed-vertical-crop.md), written by the
    # worker's framing pass. 'pending' until analyzed; 'framed' = a full-height
    # 9:16 window centered at crop_center_x (0..1 fraction of source width);
    # 'letterbox' = detection did not clear the trust bar (unverified speaker,
    # no/ambiguous/unstable faces) so clients render the full frame — the
    # fallback is product behavior, never an error; 'failed' = analysis errored
    # (terminal until manually reset). Framing the WRONG person under a named
    # caption is the spec's kill condition — everything below the bar
    # letterboxes. framing_detail is server-side diagnostics, never exposed.
    framing_status: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="pending"
    )
    crop_center_x: Mapped[float | None] = mapped_column(Float, nullable=True)
    framing_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    framing_detail: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    framed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Who generated the row: 'legacy' (stategov-app job) or 'core' (this
    # module's AI pass, specs/core-ai-content.md). Never served.
    source: Mapped[str] = mapped_column(String(8), nullable=False, server_default="legacy")

    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        CheckConstraint(
            "kind IN (" + ", ".join(f"'{v}'" for v in MOMENT_KIND_VALUES) + ")",
            name="hearing_moments_kind_check",
        ),
        CheckConstraint(
            "disposition IS NULL OR disposition IN ("
            + ", ".join(f"'{v}'" for v in MOMENT_DISPOSITION_VALUES)
            + ")",
            name="hearing_moments_disposition_check",
        ),
        CheckConstraint("start_ms < end_ms", name="hearing_moments_span_check"),
        Index("hearing_moments_hearing_idx_uq", "hearing_id", "idx", unique=True),
        Index(
            "hearing_moments_legislator_idx",
            "legislator_id",
            postgresql_where=sql_text("legislator_id IS NOT NULL"),
        ),
        Index(
            "hearing_moments_bill_idx",
            "bill",
            postgresql_where=sql_text("bill IS NOT NULL"),
        ),
        CheckConstraint(
            "framing_status IN ('pending', 'framed', 'letterbox', 'failed')",
            name="hearing_moments_framing_status_check",
        ),
        Index(
            "hearing_moments_framing_pending_idx",
            "framing_status",
            postgresql_where=sql_text("framing_status = 'pending'"),
        ),
    )


# ---------------------------------------------------------------------------
# Entity-correction review queue — stub for W3 (drained later)
# ---------------------------------------------------------------------------


class EntityReviewQueue(Base):
    """Ambiguous proper-noun corrections awaiting human review. Stub created now
    (0009) for the shared spine; written/drained by the entity-correction pass
    (W3) in a later phase. Mirrors the speaker_review_queue status pattern."""

    __tablename__ = "entity_review_queue"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("hearings.id", ondelete="CASCADE"),
        nullable=False,
    )
    segment_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_token: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[str | None] = mapped_column(Text, nullable=True)
    candidates: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="pending"
    )
    resolved_replacement: Mapped[str | None] = mapped_column(Text, nullable=True)
    resolved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'resolved', 'skipped')",
            name="entity_review_queue_status_check",
        ),
        Index("entity_review_queue_status_idx", "status", "created_at"),
    )


# ---------------------------------------------------------------------------
# Transcript segments
# ---------------------------------------------------------------------------

SOURCE_METHOD_VALUES = ("voice_match", "evidence", "manual", "unknown", "mixed", "speaker_v2", "verified_auto")


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    idx: Mapped[int] = mapped_column(Integer, nullable=False)

    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)

    text: Mapped[str] = mapped_column(Text, nullable=False)

    diarization_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    # Non-legislator speaker identity (witness / agency / public). Parallel to
    # legislator_id; at most one is set. App-level join to external_speakers (no
    # FK, mirroring legislator_id / module isolation). Lets external voices be
    # shown by name and auto-attributed by the re-match sweep.
    external_speaker_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_method: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="unknown"
    )
    evidence: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # Per-word timing captured from AssemblyAI (additive, nullable):
    # [{text, start_ms, end_ms, confidence}]. AssemblyAI returns this for free;
    # persisting it lets the sub-segment split snap to a real word boundary
    # instead of interpolating from a character offset. NULL for rows imported
    # before 0016 and for ported v1 transcripts.
    words: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    # Derived readability link (Phase 1b). Nullable + additive: raw utterances
    # remain the source of truth; turns are a rebuildable cache. SET NULL on
    # turn delete so a rebuild never orphans a segment.
    turn_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("transcript_turns.id", ondelete="SET NULL"),
        nullable=True,
    )
    # Entity-correction provenance (W3; written by a later phase). Preserves the
    # raw ASR + applied/queued replacements; NULL until the correction pass runs.
    text_corrections: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        CheckConstraint(
            "source_method IN ("
            + ", ".join(f"'{v}'" for v in SOURCE_METHOD_VALUES)
            + ")",
            name="transcript_segments_source_method_check",
        ),
        Index("transcript_segments_hearing_idx", "hearing_id", "idx", unique=True),
        Index(
            "transcript_segments_legislator_idx",
            "legislator_id",
            postgresql_where=sql_text("legislator_id IS NOT NULL"),
        ),
        Index(
            "transcript_segments_external_speaker_idx",
            "external_speaker_id",
            postgresql_where=sql_text("external_speaker_id IS NOT NULL"),
        ),
        Index("transcript_segments_turn_idx", "turn_id"),
    )


class TranscriptTurn(Base):
    """Reader-sized speaker turn — consecutive same-speaker utterances grouped
    for display. A rebuildable cache over `transcript_segments` (which stay 1:1
    with AssemblyAI utterances). Built by speakers/turns.py."""

    __tablename__ = "transcript_turns"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    diarization_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    external_speaker_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    source_method: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="unknown"
    )
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    seg_start_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    seg_end_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    utterance_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="1"
    )
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        Index(
            "transcript_turns_hearing_idx", "hearing_id", "turn_index", unique=True
        ),
        Index(
            "transcript_turns_external_speaker_idx",
            "external_speaker_id",
            postgresql_where=sql_text("external_speaker_id IS NOT NULL"),
        ),
    )


# ---------------------------------------------------------------------------
# Voice profiles (per legislator centroid)
# ---------------------------------------------------------------------------


SPEAKER_KIND_VALUES = ("legislator", "external")


class ExternalSpeaker(Base):
    """Non-legislator hearing speakers — lobbyists, witnesses, agency
    officials, citizens. Media-module-owned because platform's `entities`
    table is empty as of 2026-05-21. `entity_id` is reserved for the
    future upgrade when platform populates entities; until then this is
    the source of truth for non-legislator identities."""

    __tablename__ = "external_speakers"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    display_name: Mapped[str] = mapped_column(Text, nullable=False)
    # Lowercased, trimmed, single-spaced — unique to prevent split
    # spellings (e.g. "John Smith" vs "john smith ") creating dupe profiles.
    display_name_normalized: Mapped[str] = mapped_column(
        Text, nullable=False, unique=True
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Who the speaker is — 'witness' | 'agency' | 'lobbyist' | 'citizen'.
    # NULL = untyped (pre-tagging rows). Operator-asserted via the correction
    # dialog's create flow; newest assertion wins.
    kind: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at()
    created_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Future FK to platform.entities. NULL until platform's entity table
    # is populated; admin can run a one-off backfill at that point.
    entity_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)


class VoiceProfile(Base):
    """One centroid per identity. Polymorphic: either a legislator
    (legislator_id set, FK to platform.legislators by UUID with no DB
    integrity check per module-isolation rule) or an external speaker
    (external_speaker_id set, FK to external_speakers). Exactly one of
    the two FK columns is non-null — enforced by a CHECK constraint at
    the DB level (see alembic 0006)."""

    __tablename__ = "voice_profiles"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    speaker_kind: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="legislator"
    )
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    external_speaker_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("external_speakers.id", ondelete="RESTRICT"),
        nullable=True,
    )
    centroid: Mapped[list[float]] = mapped_column(
        ARRAY(DOUBLE_PRECISION), nullable=False
    )
    sample_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Trust state (alembic 0022). A profile can be internally consistent and still
    # be the WRONG person, because enrollment clips were cut from diarization
    # clusters a human named. Similarity cannot detect that; only comparing the
    # profile against its own namesake's independently-labelled speech in another
    # hearing can. scripts/verify_profiles.py writes these.
    identity_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    identity_verified_sim: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Quarantine excludes a profile from matching WITHOUT deleting its clips —
    # they are the evidence for the diagnosis and for any later re-derive.
    quarantined_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    quarantine_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


# ---------------------------------------------------------------------------
# Voice enrollment clips (raw embeddings kept for re-centroid runs)
# ---------------------------------------------------------------------------


class VoiceEnrollmentClip(Base):
    __tablename__ = "voice_enrollment_clips"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    voice_profile_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("voice_profiles.id", ondelete="CASCADE"),
        nullable=False,
    )
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    segment_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        ARRAY(DOUBLE_PRECISION), nullable=False
    )
    confirmed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    confirmed_by: Mapped[str] = mapped_column(String(128), nullable=False)

    __table_args__ = (
        Index("voice_enrollment_clips_profile_idx", "voice_profile_id"),
    )


# ---------------------------------------------------------------------------
# Speaker review queue
# ---------------------------------------------------------------------------

REVIEW_STATUS_VALUES = ("pending", "resolved", "skipped")


class SpeakerReviewQueue(Base):
    __tablename__ = "speaker_review_queue"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    diarization_label: Mapped[str] = mapped_column(String(64), nullable=False)
    transcript_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    candidates: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)

    clip_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    clip_start_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    clip_end_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    utterance_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Per-label ECAPA embeddings preserved at enqueue time (worker.py). Each
    # element is a 192-dim list[float]. NULL on legacy rows enqueued before
    # 0005; admin endpoints fall back to re-extracting from clip_url.
    embeddings: Mapped[list[list[float]] | None] = mapped_column(JSONB, nullable=True)

    # voice_profile_ids (str) the operator explicitly REJECTED for this label via
    # the "No" button ("not this person"). Negative filter: never shown as a
    # candidate for this label again, and a re-match never auto-attributes them
    # here. Migration 0011_negative_filter.
    rejected_profile_ids: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default="[]"
    )

    status: Mapped[str] = mapped_column(
        String(16), nullable=False, server_default="pending"
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    resolution: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        CheckConstraint(
            "status IN ("
            + ", ".join(f"'{v}'" for v in REVIEW_STATUS_VALUES)
            + ")",
            name="speaker_review_queue_status_check",
        ),
        Index("speaker_review_queue_status_idx", "status", "created_at"),
    )


# ---------------------------------------------------------------------------
# Speaker confirmations (audit log)
# ---------------------------------------------------------------------------

CONFIRMATION_ACTION_VALUES = (
    "approve", "correct", "split", "skip", "undo", "mark_mixed", "reject",
    # Automated: the trickle-loop re-match auto-attributed a pending label
    # (acted_by='auto-rematch'). Logged so auto writes sit in the same audit
    # trail as human verdicts and are queryable/reversible. Migration 0012.
    "rematch",
)


class SpeakerConfirmation(Base):
    __tablename__ = "speaker_confirmations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    diarization_label: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    acted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    acted_by: Mapped[str] = mapped_column(String(128), nullable=False)
    detail: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "action IN ("
            + ", ".join(f"'{v}'" for v in CONFIRMATION_ACTION_VALUES)
            + ")",
            name="speaker_confirmations_action_check",
        ),
        Index("speaker_confirmations_hearing_idx", "hearing_id"),
    )


# ---------------------------------------------------------------------------
# Speaker-ID v2 (shadow). Migration 0023. Results live in their own tables so
# everything automatic stays reversible and never touches transcript_segments,
# the review queue or voice_profiles. Plain float4[] (no pgvector): the library
# is small and always loaded whole.
# ---------------------------------------------------------------------------


class VoiceLibraryV2(Base):
    """Per-identity, per-hearing anchor centroid (speakers/v2/library.py). Rows
    enrolled from archived video have no prod hearing: hearing_id is NULL and
    `ref` names the source meeting (e.g. 'arc-30908')."""

    __tablename__ = "voice_library_v2"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    # 'leg:<legislator uuid>' | 'ext:<normalized name>'
    identity_key: Mapped[str] = mapped_column(Text, nullable=False)
    display_name: Mapped[str] = mapped_column(Text, nullable=False)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    hearing_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=True
    )
    ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    centroid: Mapped[list[float]] = mapped_column(ARRAY(REAL), nullable=False)
    n_turns: Mapped[int] = mapped_column(Integer, nullable=False)
    # anchor | research | archive
    source: Mapped[str] = mapped_column(String(16), nullable=False, server_default="anchor")
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        UniqueConstraint("identity_key", "hearing_id", name="uq_voice_library_v2_key"),
        Index("voice_library_v2_hearing_idx", "hearing_id"),
        Index("uq_voice_library_v2_ref", "identity_key", "ref", unique=True,
              postgresql_where=sql_text("ref IS NOT NULL")),
        CheckConstraint("hearing_id IS NOT NULL OR ref IS NOT NULL", name="ck_voice_library_v2_origin"),
    )


class SpeakerV2Turn(Base):
    """One v2 naming decision per transcript turn (shadow output)."""

    __tablename__ = "speaker_v2_turns"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    segment_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    identity_key: Mapped[str] = mapped_column(Text, nullable=False)
    display_name: Mapped[str] = mapped_column(Text, nullable=False)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    # anchor | weak-text | voice-in | voice-lib | cluster | ccen-in | ccen-lib | chair
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    run_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("hearing_id", "segment_idx", name="uq_speaker_v2_turns_seg"),
    )


# ---------------------------------------------------------------------------
# Core AI content (specs/core-ai-content.md)
# ---------------------------------------------------------------------------


class HearingRecap(Base):
    """A cited AI recap of one hearing. ``sentences`` is a list of
    ``{"text", "citations": [{"seg_idx", "start_ms", "end_ms"}]}``; every
    sentence survived the citation gate in ``ai_content/recaps.py``. A hearing
    with no surviving sentence has no row (nothing is shown)."""

    __tablename__ = "hearing_recaps"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"),
        nullable=False, unique=True,
    )
    sentences: Mapped[list] = mapped_column(JSONB, nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(16), nullable=False)
    # Sentences the gate dropped (diagnostics, never served).
    dropped: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class AiSpend(Base):
    """One model call and what OpenRouter says it cost. The weekly budget
    check sums this per feature."""

    __tablename__ = "ai_spend"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    feature: Mapped[str] = mapped_column(String(32), nullable=False)
    task: Mapped[str] = mapped_column(String(16), nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    hearing_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    cost_usd: Mapped[float] = mapped_column(Numeric(12, 6), nullable=False)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (Index("ai_spend_feature_created_idx", "feature", "created_at"),)


class AiHandoffCheck(Base):
    """The daily moments hand-off check: did every eligible hearing get core
    moments? One row per feature per day."""

    __tablename__ = "ai_handoff_checks"

    feature: Mapped[str] = mapped_column(String(32), primary_key=True)
    check_date: Mapped[date_t] = mapped_column(Date, primary_key=True)
    eligible: Mapped[int] = mapped_column(Integer, nullable=False)
    covered: Mapped[int] = mapped_column(Integer, nullable=False)
    clean: Mapped[bool] = mapped_column(Boolean, nullable=False)
    detail: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = _created_at()


# ---------------------------------------------------------------------------
# Swipe review (migration 0027, swipe.py). One queue of yes/no cards; decks are
# filters over it. A card names exactly one hearing and the segments its
# verdict touches.
# ---------------------------------------------------------------------------

REVIEW_DECKS = ("auto_spot", "misheard", "rename", "entity")
REVIEW_CARD_STATUSES = ("pending", "confirmed", "rejected", "skipped", "stale", "withdrawn")


class ReviewCard(Base):
    __tablename__ = "review_cards"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    deck: Mapped[str] = mapped_column(String(16), nullable=False)
    # 'speaker' (a name on segments) | 'text' (a spelling in a segment's text)
    kind: Mapped[str] = mapped_column(String(8), nullable=False)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    segment_idxs: Mapped[list[int]] = mapped_column(ARRAY(Integer), nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    proposed_name: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str | None] = mapped_column(Text, nullable=True)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    external_speaker_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    identity_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_token: Mapped[str | None] = mapped_column(Text, nullable=True)
    replacement: Mapped[str | None] = mapped_column(Text, nullable=True)
    # One plain line shown on the card.
    evidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    dedupe_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    sort_key: Mapped[float] = mapped_column(Float, nullable=False, server_default="0")
    status: Mapped[str] = mapped_column(String(12), nullable=False, server_default="pending")
    verdict_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    verdict_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # What the verdict replaced, for an exact undo.
    prior: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    meta: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        CheckConstraint(
            "deck IN (" + ", ".join(f"'{v}'" for v in REVIEW_DECKS) + ")",
            name="review_cards_deck_check",
        ),
        CheckConstraint("kind IN ('speaker', 'text')", name="review_cards_kind_check"),
        CheckConstraint(
            "status IN (" + ", ".join(f"'{v}'" for v in REVIEW_CARD_STATUSES) + ")",
            name="review_cards_status_check",
        ),
        Index("review_cards_deck_status_idx", "deck", "status", "sort_key"),
        Index("review_cards_hearing_idx", "hearing_id"),
    )


class ReviewCardEvent(Base):
    __tablename__ = "review_card_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    card_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("review_cards.id", ondelete="CASCADE"), nullable=False
    )
    # confirm | reject | skip | undo | stale
    action: Mapped[str] = mapped_column(String(12), nullable=False)
    acted_by: Mapped[str] = mapped_column(String(128), nullable=False)
    acted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    detail: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    __table_args__ = (Index("review_card_events_by_idx", "acted_by", "acted_at"),)


PROPOSAL_STATUSES = ("pending", "accepted", "rejected", "withdrawn", "paused", "stale")


class SpeakerProposal(Base):
    """A reader's rename sent from The Floor (shared-speaker-corrections spec).
    A tip, never a fact: it changes the transcript only through its card."""

    __tablename__ = "speaker_proposals"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    proposer: Mapped[str] = mapped_column(String(128), nullable=False)  # Clerk user id
    proposer_issuer: Mapped[str | None] = mapped_column(String(256), nullable=True)  # Clerk instance
    proposer_org: Mapped[str | None] = mapped_column(String(128), nullable=True)
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    segment_idxs: Mapped[list[int]] = mapped_column(ARRAY(Integer), nullable=False)
    # {idx: "start_ms:text hash"} when proposed; a mismatch means the segments moved
    segment_prints: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    scope: Mapped[str] = mapped_column(String(8), nullable=False)
    name: Mapped[str | None] = mapped_column(Text, nullable=True)
    legislator_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    not_this_person: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    status: Mapped[str] = mapped_column(String(12), nullable=False, server_default="pending")
    card_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("review_cards.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = _created_at()
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint(
            "status IN (" + ", ".join(f"'{v}'" for v in PROPOSAL_STATUSES) + ")",
            name="speaker_proposals_status_check",
        ),
        Index("speaker_proposals_proposer_idx", "proposer", "created_at"),
        Index("speaker_proposals_card_idx", "card_id"),
    )


# Post-meeting pipeline stages, in pipeline order (W106B spec section 4.0).
# `matched` (voice match done) sits between transcript and speaker v2.
HEARING_STAGES = (
    "live_ended",
    "vod_final",
    "downloaded",
    "ready",
    "transcript_ready",
    "matched",
    "speaker_v2_done",
    "moments_done",
    "clip_snapshot",
)


class HearingStageEvent(Base):
    """When a hearing first reached one post-meeting pipeline stage.

    One row per (hearing, stage): the first arrival is the latency fact, so a
    re-run never moves it (stages.record is insert-or-ignore). `at` also feeds
    the `updated_since` cursor on the public hearing and moment lists, so a
    consumer (the-clip-api) refreshes only hearings that moved.
    """

    __tablename__ = "hearing_stage_events"

    id: Mapped[uuid.UUID] = _uuid_pk()
    hearing_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("hearings.id", ondelete="CASCADE"), nullable=False
    )
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    detail: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        UniqueConstraint("hearing_id", "stage", name="hearing_stage_events_hearing_stage_key"),
        CheckConstraint(
            "stage IN (" + ", ".join(f"'{v}'" for v in HEARING_STAGES) + ")",
            name="hearing_stage_events_stage_check",
        ),
        Index("hearing_stage_events_at_idx", "at"),
        Index("hearing_stage_events_stage_at_idx", "stage", "at"),
    )
