"""Pydantic schemas for admin + public APIs."""

from __future__ import annotations

import uuid
from datetime import date as date_t
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class CandidateOut(BaseModel):
    # Universal identifier on the polymorphic profile (alembic 0006). NULL for
    # an evidence candidate (a roster/witness name proposed from transcript text
    # that has no voiceprint yet); such rows carry source='evidence' and a
    # legislator_id or external_speaker_id instead.
    voice_profile_id: uuid.UUID | None = None
    speaker_kind: str  # 'legislator' | 'external'
    # Kind-specific identifiers — exactly one is set, mirrors the
    # voice_profiles CHECK constraint.
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    name: str
    similarity: float
    # `confidence` mirrors `similarity` for v1-React compat (CandidateCard +
    # ConfidenceRing both expect a 0..1 `confidence` field).
    confidence: float
    chamber: str | None = None
    party: str | None = None
    role: str  # "Senator" | "Representative" | "Legislator" | "External Speaker"
    affiliation: str | None = None
    # Deterministic arkleg portrait for legislators (None for externals / unknown).
    # The reviewer matches faces+voices; the client hides the image if it 404s.
    photo_url: str | None = None
    reasons: list[str] = Field(default_factory=list)
    source: str = "voice_match"


class ReviewItemOut(BaseModel):
    id: int
    hearing_id: uuid.UUID
    speaker_label: str
    current_name: str
    confidence: float
    transcript_excerpt: str | None = None
    candidates: list[CandidateOut]
    clip_url: str | None = None
    clip_start_seconds: float | None = None
    clip_end_seconds: float | None = None
    video_url: str | None = None
    hearing_name: str | None = None
    hearing_date: str | None = None
    committee_name: str | None = None
    utterance_count: int | None = None
    total_duration_seconds: float | None = None
    status: str
    created_at: datetime


class ReviewQueueListItem(BaseModel):
    id: int
    hearing_id: uuid.UUID
    hearing_name: str | None = None
    hearing_date: date_t | None = None
    speaker_label: str
    candidate_count: int
    status: str
    created_at: datetime


class CurrentResponse(BaseModel):
    item: ReviewItemOut | None
    queue_position: int = 0
    queue_total: int = 0


class CorrectPayload(BaseModel):
    """Resolution payload for /correct + /bulk-correct.

    Exactly one of the three identifier forms should be set:
      - `legislator_id` — explicit platform legislator UUID
      - `external_speaker_id` — explicit non-legislator UUID (already
        exists in external_speakers)
      - `correct_name` — free-text name. Backend tries fuzzy legislator
        match first; falls back to upserting an external_speakers row by
        normalized display name.
    """
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    correct_name: str | None = Field(
        None,
        description=(
            "Fallback when client only has a name. Resolved via "
            "search_legislators first, then upserted into "
            "external_speakers if no legislator match."
        ),
    )


class SplitPayload(BaseModel):
    keep_indices: list[int]
    split_indices: list[int]


class AssignSegmentsPayload(BaseModel):
    """Per-segment assignment for the editorial hearing-walk's split mode.

    The operator picks a subset of segment indices under one diarization
    label that they want to peel off to a different speaker. Same identity
    resolution as CorrectPayload — legislator_id | external_speaker_id |
    correct_name (with fuzzy legislator match then external upsert).

    The remaining unselected segments under the same diarization label
    stay pending on the queue row, so the operator can do another
    pass (assign-segments, correct, or skip) on them.
    """
    segment_indices: list[int] = Field(..., min_length=1)
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    correct_name: str | None = None
    # Subset of `segment_indices` to actually ENROLL into the voiceprint
    # (insert clips + recompute centroid). All `segment_indices` are still
    # ATTRIBUTED to the identity; only these teach the centroid. Used by the
    # one-clip "Confirm" loop: label the whole cluster, but learn only from
    # the vetted clean turn so messy/outlier audio can't poison the profile.
    # None (default) = enroll everything, preserving the split-mode behavior.
    enroll_only_indices: list[int] | None = None
    # Operator-asserted speaker type — applied to the external_speakers row when
    # correct_name resolves/creates one ('witness' also records the person as an
    # operator-sourced witness on this hearing). Ignored for legislators.
    speaker_kind: Literal["witness", "agency", "lobbyist", "citizen"] | None = None


class AssignSegmentsResult(BaseModel):
    ok: bool
    voice_profile_id: uuid.UUID
    segments_assigned: int
    enrolled_clips: int
    queue_resolved: bool


class ReassignLabelPayload(BaseModel):
    """Reassign an already-attributed diarization label (e.g. a confidently
    voice-matched speaker the worker never queued for review) to a new identity.

    Scoped by (hearing, diarization_label) rather than a review-queue item id, so
    it works even when no SpeakerReviewQueue row exists — the endpoint ensures one.
    Same identity resolution as CorrectPayload. `segment_indices` defaults to EVERY
    segment under the label (whole-speaker reassign); pass a subset to reassign just
    those lines. Runs the same override path as assign-segments, so prior enrollment
    clips are cleaned up before re-attribution and the old profile isn't poisoned.
    """
    diarization_label: str = Field(..., min_length=1)
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    correct_name: str | None = None
    segment_indices: list[int] | None = None
    # When true (default), the corrected voice is enrolled into the speaker's
    # profile in the BACKGROUND after the (instant) re-attribution — so the
    # voiceprint improves and the worker's periodic re-match sweep propagates the
    # fix across the backlog. Set false to only fix this transcript's labels.
    enroll: bool = True
    # See AssignSegmentsPayload.speaker_kind.
    speaker_kind: Literal["witness", "agency", "lobbyist", "citizen"] | None = None


class MarkMixedPayload(BaseModel):
    """Tag N segments as 'mixed' — multiple voices in one diarized
    utterance. No identity, no enrollment, no centroid impact. The
    segments are isolated from future voice-fingerprinting work."""
    segment_indices: list[int] = Field(..., min_length=1)


class MarkMixedResult(BaseModel):
    ok: bool
    segments_marked: int
    queue_resolved: bool


class SplitSegmentPayload(BaseModel):
    """Sub-segment split (#29): one diarized utterance contains TWO voices —
    bleed-over at the start or end of a segment. The operator picks a word
    boundary in the text; the segment is cut into two rows there and ONE half
    is reassigned to a different identity (same resolution as CorrectPayload).

    There is no word-level timing, so the audio boundary is interpolated
    proportionally from the character offset. Because that boundary is
    approximate, NEITHER half is ever enrolled into a voice profile, and any
    clips previously enrolled from the original (bled) segment are cleaned up.
    """
    # Character offset into the segment's text where the SECOND half begins.
    split_offset: int = Field(..., ge=1)
    # Which half belongs to the identity below; the other half keeps the
    # segment's current attribution untouched.
    reassign: Literal["first", "second"]
    # Optimistic-concurrency guard: reject the split if the stored text no
    # longer matches what the operator saw (e.g. an entity-correction pass
    # rewrote it between fetch and save).
    expected_text: str | None = None
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    correct_name: str | None = None
    # See AssignSegmentsPayload.speaker_kind.
    speaker_kind: Literal["witness", "agency", "lobbyist", "citizen"] | None = None


class SplitSegmentResult(BaseModel):
    ok: bool
    first_idx: int
    second_idx: int
    split_ms: int
    clips_cleaned: int


class ActionResult(BaseModel):
    ok: bool
    next_item_id: int | None = None
    new_speaker_label: str | None = None


class RejectPayload(BaseModel):
    """The 'No' button: the operator says this label is NOT this candidate,
    without claiming who it is. Exactly one identifier is set: voice_profile_id
    for a voice candidate, or legislator_id / external_speaker_id for an
    evidence candidate (which has no voiceprint)."""

    voice_profile_id: uuid.UUID | None = None
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None


class RejectResult(BaseModel):
    ok: bool
    item_id: int
    # Remaining candidates after dropping the rejected one(s) — the next best
    # guess the UI re-asks about, or empty (→ fall to roster search).
    candidates: list[CandidateOut]
    rejected_count: int


class RematchResult(BaseModel):
    """Outcome of an on-demand single-item rematch. Observe-only — the item's
    candidate suggestions are refreshed against the current profiles, but its
    status/resolution are never touched (the operator still confirms)."""

    ok: bool
    item_id: int
    candidates: list[CandidateOut]
    top_similarity: float
    # False when there were no usable embeddings or no profiles to match against
    # — candidates are returned unchanged in that case.
    refreshed: bool
    detail: str | None = None


class SearchResultOut(BaseModel):
    """One row of the legislator+external speaker search response.

    `legislator_id` and `external_speaker_id` are mutually exclusive — at
    most one is set, with `kind` discriminating. Frontends should send
    whichever ID is populated back as the resolution payload.
    """
    kind: str  # 'legislator' | 'external'
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    name: str
    role: str
    affiliation: str | None = None
    photo_url: str | None = None  # arkleg portrait for legislators; None otherwise
    source: str = "platform"


class SearchResponse(BaseModel):
    results: list[SearchResultOut]


class ClusterMemberOut(BaseModel):
    item_id: int
    hearing_id: uuid.UUID
    hearing_name: str | None = None
    hearing_date: date_t | None = None
    diarization_label: str
    transcript_excerpt: str | None = None
    clip_url: str | None = None
    clip_start_seconds: float | None = None
    clip_end_seconds: float | None = None
    utterance_count: int | None = None
    total_duration_seconds: float | None = None


class ClusterCandidateRollupOut(BaseModel):
    voice_profile_id: uuid.UUID
    speaker_kind: str  # 'legislator' | 'external'
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    name: str | None = None
    role: str | None = None
    affiliation: str | None = None
    support_count: int
    max_similarity: float
    mean_similarity: float


class ClusterOut(BaseModel):
    cluster_id: str
    size: int
    total_utterances: int
    total_duration_seconds: float
    members: list[ClusterMemberOut]
    candidate_rollup: list[ClusterCandidateRollupOut]


class ClustersResponse(BaseModel):
    threshold: float
    total_pending: int
    total_with_embeddings: int
    clusters: list[ClusterOut]  # size >= 2
    singletons: list[ClusterMemberOut]  # size == 1 cluster members


class BulkCorrectPayload(BaseModel):
    """Cluster-mode bulk resolution. Same identity-resolution rules as
    CorrectPayload — exactly one of legislator_id / external_speaker_id /
    correct_name should be set."""
    item_ids: list[int] = Field(..., min_length=1)
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    correct_name: str | None = None


class BulkCorrectResult(BaseModel):
    ok: bool
    resolved_count: int
    enrolled_clips: int
    skipped_item_ids: list[int] = Field(default_factory=list)


class PendingHearingOut(BaseModel):
    hearing_id: uuid.UUID
    title: str | None = None
    date: date_t | None = None
    committee_name: str | None = None
    duration_ms: int | None = None
    pending_count: int
    total_labels: int  # total diarization labels with pending queue items
    jurisdiction: str = "AR"  # two-letter state scope; drives the list's AR/MS badge


class PendingHearingsResponse(BaseModel):
    hearings: list[PendingHearingOut]


class HearingSpeakerSummary(BaseModel):
    """One unresolved diarization label on a hearing-walk page."""
    item_id: int
    diarization_label: str
    utterance_count: int
    total_duration_seconds: float
    first_appearance_seconds: float
    transcript_excerpt: str | None = None
    candidates: list[CandidateOut]
    # Worker top-1 (most likely speaker per voice match)
    top_candidate_confidence: float = 0.0


class HearingReviewOut(BaseModel):
    hearing_id: uuid.UUID
    title: str | None = None
    date: date_t | None = None
    committee_name: str | None = None
    # Two-letter state scope. The review screen passes this to the candidate
    # search so an MS hearing only ever offers MS legislators.
    jurisdiction: str = "AR"
    video_url: str | None = None
    audio_url: str | None = None
    duration_ms: int | None = None
    # The de-duplicated content length: when the recording is flagged as doubled,
    # this is the loop point (where the replay begins) so the reviewer's player can
    # clamp seeks/scrubber to the real meeting and not wander into the repeat.
    # Equals duration_ms when not doubled. Null when unknown.
    content_duration_ms: int | None = None
    # Approximate [start_ms, end_ms] of the replayed tail when flagged, else null.
    # Segments starting inside it are the SAME proceeding again — the UI greys
    # them out rather than letting the operator review duplicates.
    duplicated_span_ms: list[int] | None = None
    # Admin-only shape: KEEPS full speaker identity. The review queue is how the
    # retained attribution is produced and corrected, so it must not be stripped.
    segments: list[AdminTranscriptSegmentOut]
    speakers: list[HearingSpeakerSummary]
    # Already-resolved labels — show them with their assigned identity so
    # the operator can spot-check without thinking they're missed work.
    resolved_speakers: list[HearingSpeakerSummary] = Field(default_factory=list)


class LegislatorSaturation(BaseModel):
    voice_profile_id: uuid.UUID
    speaker_kind: str  # 'legislator' | 'external'
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    name: str | None = None
    sample_count: int
    last_updated: datetime | None = None


class SaturationResponse(BaseModel):
    total_profiles: int
    total_pending_review: int
    legislators: list[LegislatorSaturation]


# ---------------------------------------------------------------------------
# Public read schemas — transcript + hearing surface
# ---------------------------------------------------------------------------


class PublishedSpeakerOut(BaseModel):
    """Who spoke, on a public segment or turn, ONLY where the name clears the
    publish bar (D16 as amended 2026-10-19, see speakers/published.py): a person or independent voice and spoken evidence
    confirmed it (verified=True), or speaker ID v2 named it at the auto tier
    (verified=False, which a reader must mark as automatic and correctable).
    No confidence and no source method are served."""

    name: str
    # Platform legislator UUID; null for a non-legislator (witness, agency).
    legislator_id: uuid.UUID | None = None
    verified: bool
    verification_source: str | None = None


class TranscriptSegmentOut(BaseModel):
    """One served unit of transcript speech. Its only speaker identity is the
    optional `speaker`, set only where the name clears the publish bar (see
    PublishedSpeakerOut) and null otherwise. No legislator id or name, external
    speaker id, attribution confidence or source method at the top level."""

    idx: int
    start_ms: int
    end_ms: int
    text: str
    # OPAQUE within-hearing grouping handle. It resolves to NO person, has no
    # meaning across hearings and no lookup behind it. Do NOT read it as "one
    # label = one speaker": served spans are grouped on more than the label, so
    # ADJACENT spans may repeat the same label and still be served separately,
    # and the same label may cover more than one voice. Never render it as a
    # speaker name: "Speaker 2" is exactly the failure this API forbids. An
    # unnamed turn renders as a timestamp.
    diarization_label: str | None = None
    # Per-word timing captured from AssemblyAI: [{text, start_ms, end_ms,
    # confidence}]. Lets a reader offer word-level click-to-seek inside a long
    # segment. None for hearings transcribed before this was persisted
    # (migration 0016) or when AssemblyAI returned no word list — consumers must
    # degrade to segment-level seek.
    words: list[dict] | None = None
    speaker: PublishedSpeakerOut | None = None


class AdminTranscriptSegmentOut(BaseModel):
    """INTERNAL operator shape for the /admin review queue only.

    This is the surface that PRODUCES and corrects the diarized attribution the
    platform retains for turn grouping and search recall, so it keeps full
    speaker identity. It is a deliberate full copy of the pre-suppression
    segment shape rather than a subclass of TranscriptSegmentOut: the two
    surfaces are independent now, and neither may gain or lose a field by
    inheriting from the other. Never serve this from a public path."""

    idx: int
    start_ms: int
    end_ms: int
    text: str
    diarization_label: str | None = None
    legislator_id: uuid.UUID | None = None
    legislator_name: str | None = None
    external_speaker_id: uuid.UUID | None = None
    # Server-resolved display name — the legislator's name OR the external
    # speaker's name, whichever is attributed. Consumers should prefer this over
    # legislator_name so non-legislator speakers show by name too.
    speaker_display_name: str | None = None
    confidence: float | None = None
    source_method: str
    words: list[dict] | None = None


class TranscriptTurnOut(BaseModel):
    """A reader-sized speaker turn (consecutive same-speaker utterances).
    Returned when get_transcript is called with ?shape=turns.

    Like TranscriptSegmentOut its only identity is the optional `speaker`,
    under the same publish bar. Turns are GROUPED on the retained internal
    attribution, so every segment of a turn shares that speaker."""

    turn_index: int
    start_ms: int
    end_ms: int
    text: str
    # OPAQUE within-hearing grouping key only — see TranscriptSegmentOut. It
    # resolves to no person and must never be rendered as a speaker name.
    diarization_label: str | None = None
    utterance_count: int
    speaker: PublishedSpeakerOut | None = None


class HearingRoleHolderOut(BaseModel):
    """A person holding a scheduled ROLE at a hearing — the committee's chair as
    of that date, or an agenda item's presenting sponsor.

    This is a fact about the record (a roster row, a sponsor row), NOT a claim
    about a voice. Nothing here says this person spoke, or when: a vice-chair
    presiding and a sponsor sending a proxy are both routine. It is populated
    only when the record names exactly one person; zero or more than one means
    the field is omitted entirely, never a nearest-match.
    """

    # Platform legislator UUID when it resolves unambiguously. Null (with the
    # name intact) when it doesn't — the name is the fact, the id a convenience.
    legislator_id: uuid.UUID | None = None
    arkleg_member_id: str | None = None
    full_name: str
    party: str | None = None
    chamber: str | None = None
    district: str | None = None
    # Which structured record this name was read off: "committee_roster" for a
    # chair, "bill_sponsor" for a presenter. A served label has to be able to
    # cite its own provenance, otherwise a consumer cannot tell a roster fact
    # from a sponsor fact and neither can a support ticket. Closed on purpose:
    # the two legal values are the contract, and OpenAPI should say so.
    source: Literal["committee_roster", "bill_sponsor"]


class HearingAgendaItemOut(BaseModel):
    """One bill scheduled on the hearing's agenda, sorted by `item_order`.

    `presented_by` is the bill's sole primary sponsor — who was SCHEDULED to
    present it, not who was recorded speaking. It carries no timestamp, segment
    index or diarization label by design: nothing here may be mapped back onto a
    transcript turn.
    """

    # Null when the record states no position. Ordered items sort first by this
    # number; unordered ones follow in the order the record listed them, rather
    # than being coerced to 0 and jumping the queue.
    item_order: int | None = None
    # Measure number as printed (e.g. "HB1001"); null on a bill-less item.
    bill_id: str | None = None
    bill_title: str | None = None
    bill_subtitle: str | None = None
    # Omitted unless the bill has exactly one primary sponsor. Co-equal
    # House/Senate leads are common in Arkansas and picking one is a fabrication.
    presented_by: HearingRoleHolderOut | None = None


class HearingTranscriptOut(BaseModel):
    hearing_id: uuid.UUID
    # Platform `scheduled_meetings.id` when the link has been resolved.
    # Consumers should join on this rather than fuzzy-matching titles —
    # media titles abbreviate (ALC-EXECUTIVE SUBCOMMITTEE) where
    # platform spells out (ARKANSAS LEGISLATIVE COUNCIL-EXECUTIVE
    # SUBCOMMITTEE), so token-match silently misses.
    platform_scheduled_meeting_id: uuid.UUID | None = None
    arkleg_hearing_id: str | None = None
    sliq_content_id: str | None = None
    title: str | None = None
    date: date_t | None = None
    video_url: str | None = None
    audio_url: str | None = None
    duration_ms: int | None = None
    # The de-duplicated content length: when the recording is flagged as doubled,
    # this is the loop point (where the replay begins) so the player can clamp the
    # scrubber to the real meeting and not show the repeat. Equals duration_ms when
    # not doubled. Null when unknown.
    content_duration_ms: int | None = None
    ingest_status: str
    # True while the segments are the live capture's provisional text
    # (live_provisional.py): live-capture clock, no speaker labels, and no video or
    # audio URL, because no recording is aligned to them yet. The archive record
    # replaces them in place under the same hearing id.
    transcript_provisional: bool = False
    # Two-letter state scope ('AR'/'MS') — render badges, never infer from title.
    jurisdiction: str = "AR"
    # Retired: the legacy uncited recap is never served (always null). The
    # cited recap is GET /hearings/{id}/recap. Kept in the shape so readers
    # that parse it keep working.
    summary: str | None = None
    summary_model: str | None = None
    summary_generated_at: datetime | None = None
    segment_count: int
    segments: list[TranscriptSegmentOut]
    # Populated only when ?shape=turns; the raw `segments` stay available so
    # consumers can drill from a turn to its utterances.
    turns: list[TranscriptTurnOut] | None = None
    # Hearing-level attribution: derived per request from the platform record,
    # never persisted and never attached to a turn. Both are scheduled facts —
    # who held the chair on this date, and who was scheduled to present each
    # agenda bill. Null whenever the record does not prove it.
    chaired_by: HearingRoleHolderOut | None = None
    # Three-state on purpose. `null` means we could NOT establish the agenda
    # (platform unreachable, unlinked hearing, malformed payload); `[]` means we
    # read the record and it shows no scheduled bills. Collapsing the two would
    # let an outage assert "nothing was scheduled" for a meeting that heard ten
    # bills, which is a fabricated count, so a consumer must render `null` as
    # "unknown" and only `[]` as "none".
    agenda: list[HearingAgendaItemOut] | None = None


class HearingListItem(BaseModel):
    hearing_id: uuid.UUID
    # See HearingTranscriptOut.platform_scheduled_meeting_id.
    platform_scheduled_meeting_id: uuid.UUID | None = None
    arkleg_hearing_id: str | None = None
    sliq_content_id: str | None = None
    title: str | None = None
    date: date_t | None = None
    ingest_status: str
    duration_ms: int | None = None
    # De-duplicated content length (loop point of a flagged doubled recording);
    # equals duration_ms when the recording isn't flagged. Consumers should
    # DISPLAY this one — duration_ms is the raw file length.
    content_duration_ms: int | None = None
    # Two-letter state scope ('AR'/'MS'). The list endpoint defaults to AR and
    # accepts ?jurisdiction= (state | ALL); this field disambiguates ALL spans.
    jurisdiction: str = "AR"
    segment_count: int
    has_transcript: bool
    # See HearingTranscriptOut.transcript_provisional.
    transcript_provisional: bool = False
    # True once the hearing has a playable recording (video_url). A hearing
    # with a transcript and no video is "Video pending" in the app; the
    # platform's video SLA watch alerts the operator when that lasts.
    has_video: bool = False
    # When ingest_status last changed (a provisional row: when the live
    # capture published it, about when the hearing ended).
    ingest_status_at: datetime | None = None
    # Retired with the legacy uncited recap: has_summary is always false and
    # the summary fields always null, even with ?include_summary=true. Use
    # has_recap and GET /hearings/{id}/recap. Kept in the shape for readers.
    has_summary: bool = False
    summary: str | None = None
    summary_model: str | None = None
    summary_generated_at: datetime | None = None
    # Cheap presence flag — true when the hearing has clip-feed moments. Drives
    # the moment generator's forward-only sweep (skip already-generated
    # hearings), mirroring has_summary.
    has_moments: bool = False
    # True when the hearing has a cited AI recap (GET /hearings/{id}/recap).
    has_recap: bool = False


class HearingListOut(BaseModel):
    hearings: list[HearingListItem]
    total: int
    # Server time of this read. Pass it back as `updated_since` to get only the
    # hearings that changed after it.
    as_of: datetime | None = None


class HearingSummaryIn(BaseModel):
    """Admin write body for setting a hearing's AI recap. The summary is
    generated by an external app-side agent and POSTed in here — this module
    never produces it. `model` is the optional name of the model that wrote it
    (stored as the hearing's summary_model)."""
    summary_text: str
    model: str | None = None


class TranscriptSearchHit(BaseModel):
    hearing_id: uuid.UUID
    # See HearingTranscriptOut.platform_scheduled_meeting_id.
    platform_scheduled_meeting_id: uuid.UUID | None = None
    hearing_title: str | None = None
    hearing_date: date_t | None = None
    arkleg_hearing_id: str | None = None
    sliq_content_id: str | None = None
    segment_idx: int
    start_ms: int
    end_ms: int
    text: str
    # Two-letter state scope of the hearing the hit belongs to. Search defaults
    # to AR so cross-state quote pollution can't happen by omission ("HB 1001"
    # exists in both states); pass ?jurisdiction=MS or ALL deliberately.
    jurisdiction: str = "AR"


class TranscriptSearchOut(BaseModel):
    # Echo of the text query.
    query: str
    total: int
    hits: list[TranscriptSearchHit]


# ---------------------------------------------------------------------------
# Witnesses — SLIQ clerk witness rows (W2)
# ---------------------------------------------------------------------------


class WitnessOut(BaseModel):
    name: str
    title: str | None = None
    org: str | None = None
    # Offset from the chapter baseline (≈ recording start); null if the SLIQ node
    # had no usable startTime.
    start_seconds: float | None = None
    # Verbatim SLIQ node text — the safety net for a best-effort comma split.
    raw_text: str


class HearingWitnessesOut(BaseModel):
    hearing_id: uuid.UUID
    witnesses: list[WitnessOut]


class ChapterOut(BaseModel):
    # Stored LLM/SLIQ chapter for a recorded hearing. `rationale` is server-side
    # only and intentionally NOT exposed here.
    idx: int
    label: str
    bill: str | None = None
    offset_seconds: int
    source: str
    model: str | None = None
    confidence: float | None = None


class HearingChaptersOut(BaseModel):
    hearing_id: uuid.UUID
    chapters: list[ChapterOut]


class ExternalSpeakerListItem(BaseModel):
    external_speaker_id: uuid.UUID
    display_name: str
    # 'witness' | 'agency' | 'lobbyist' | 'citizen' | None (untyped).
    kind: str | None = None


class ExternalSpeakersOut(BaseModel):
    speakers: list[ExternalSpeakerListItem]
    total: int


# ---------------------------------------------------------------------------
# Hearing moments (clip feed) — specs/clip-feed.md
# ---------------------------------------------------------------------------

MomentKind = Literal[
    "bill_discussion", "disposition", "member_remarks", "testimony", "other"
]
MomentDisposition = Literal["passed", "failed", "held", "no-vote"]


class MomentOut(BaseModel):
    """One ranked notable moment of a hearing. `quote` is verbatim transcript
    text (rebuilt by the generator's deterministic citation gate).

    NO speaker identity is served: a moment is a clip cut from transcript spans
    whose attribution is inferred from voice, so it carries no legislator or
    external-speaker id, no name and no attribution confidence. Render the
    quote with its timestamp and its hearing, never with a speaker. `why` is
    intentionally NOT exposed (server-side rationale only)."""

    idx: int
    start_ms: int
    end_ms: int
    # Transcript-segment span (inclusive) the moment cites — jump-to-source.
    seg_start_idx: int
    seg_end_idx: int
    title: str
    kind: str
    bill: str | None = None
    disposition: str | None = None
    quote: str
    score: float = 0.0
    model: str | None = None
    generated_at: datetime | None = None
    # V1 static 9x16 framing (specs/clip-feed-vertical-crop.md). 'framed' =
    # render a full-height 9:16 window centered at crop_center_x (0..1 of
    # source width); anything else = render the full frame (letterbox). The
    # trust bar lives in the worker's framing pass; `framing_detail` stays
    # server-side.
    framing_status: str = "pending"
    crop_center_x: float | None = None
    # A still of the moment (keyframes.py): a stable media-API URL path, set
    # when the hearing has a playable recording, else null (hide, never fake).
    thumbnail_url: str | None = None
    framing_confidence: float | None = None


class HearingMomentsOut(BaseModel):
    hearing_id: uuid.UUID
    moments: list[MomentOut]


class MomentFeedItem(MomentOut):
    """A moment with its hearing context inlined, for cross-hearing feed
    assembly (one query, no per-hearing follow-ups). `video_url` +
    `content_duration_ms` let a client play the seek-based clip directly."""

    hearing_id: uuid.UUID
    hearing_title: str | None = None
    hearing_date: date_t | None = None
    platform_scheduled_meeting_id: uuid.UUID | None = None
    arkleg_hearing_id: str | None = None
    sliq_content_id: str | None = None
    video_url: str | None = None
    duration_ms: int | None = None
    content_duration_ms: int | None = None
    jurisdiction: str = "AR"


class MomentsFeedOut(BaseModel):
    total: int
    moments: list[MomentFeedItem]
    # Server time of this read; pass back as `updated_since` (see HearingListOut).
    as_of: datetime | None = None


class RecapCitationOut(BaseModel):
    """One transcript segment a recap sentence came from. `start_ms` is the
    seek point: tapping the citation opens the video there."""

    seg_idx: int
    start_ms: int
    end_ms: int


class RecapSentenceOut(BaseModel):
    text: str
    citations: list[RecapCitationOut]


class HearingRecapOut(BaseModel):
    """A hearing's cited AI recap (specs/core-ai-content.md). Every sentence
    carries at least one citation; a hearing with no recap returns an empty
    `sentences` list, and the reader shows nothing (no card, no placeholder).
    Show `label` and `generated_at` with the text."""

    hearing_id: uuid.UUID
    label: str = "AI summary"
    generated_at: datetime | None = None
    model: str | None = None
    sentences: list[RecapSentenceOut]


class AiContentStatusOut(BaseModel):
    """Ops view of the hearing recaps and moments pass: this week's budget and
    the moments hand-off streak. Watched by stategov-ops."""

    budget: dict
    handoff: dict
    # Last model call by the pass. The key lives only on the worker, so a
    # stale value here (with eligible hearings waiting) is the missing-key or
    # stuck-worker signal.
    last_call_at: datetime | None = None


class MomentIn(BaseModel):
    """One moment in the admin replace-all write. The generator has already
    run the trust gates (neutral title, verbatim quote from real segments,
    speaker confidence bar); this module validates shape + enums and stores.
    `idx` is assigned server-side from start_ms order."""

    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., ge=1)
    seg_start_idx: int = Field(..., ge=0)
    seg_end_idx: int = Field(..., ge=0)
    title: str = Field(..., min_length=1)
    kind: MomentKind = "other"
    bill: str | None = None
    disposition: MomentDisposition | None = None
    quote: str = Field(..., min_length=1)
    legislator_id: uuid.UUID | None = None
    external_speaker_id: uuid.UUID | None = None
    speaker_confidence: float | None = None
    source_method: str = "unknown"
    score: float = Field(0.0, ge=0.0, le=1.0)
    why: str | None = None


class HearingMomentsIn(BaseModel):
    """Admin write body: the hearing's FULL moment set (replace-all — a re-run
    of the generator supersedes the previous set). An empty list clears the
    hearing's moments. `model` records which model produced the set."""

    moments: list[MomentIn]
    model: str | None = None


class HearingMomentsWriteResult(BaseModel):
    ok: bool
    hearing_id: uuid.UUID
    moments: int
