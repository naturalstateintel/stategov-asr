from datetime import datetime
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5433/legtrack_media",
        description="Async Postgres URL for the module-owned DB",
    )

    @field_validator("database_url")
    @classmethod
    def _ensure_async_driver(cls, v: str) -> str:
        # Railway injects DATABASE_URL as `postgresql://...` — coerce to asyncpg.
        if v.startswith("postgresql://"):
            return "postgresql+asyncpg://" + v[len("postgresql://") :]
        if v.startswith("postgres://"):
            return "postgresql+asyncpg://" + v[len("postgres://") :]
        return v

    # Service token used by the VPS video-downloader to POST /internal/*
    media_api_internal_token: str = ""

    # --- Semantic search (specs/omni-semantic-search.md) -------------------
    # Query-time embedding endpoint — the auth-gated proxy in front of
    # Samson's local GPU model (Tailscale Funnel). Empty = semantic search
    # off: /transcripts/search-semantic returns 503 and the app degrades to
    # keyword. Corpus embedding does NOT use this — the Samson indexer embeds
    # locally and pushes vectors in via /internal/embeddings. MUST match the
    # platform-api values (query and corpus share one model).
    embed_endpoint_url: str = ""
    embed_endpoint_token: str = ""
    embed_model: str = "snowflake-arctic-embed2"
    embed_query_timeout_s: float = 2.5
    # Dedicated secret for the Samson indexer's /internal/embeddings* sync
    # (x-stateleg-indexer-token) — deliberately NOT media_api_internal_token,
    # so the indexer never holds transcript-write credentials. Empty = off.
    embed_indexer_token: str = ""
    # Re-embed switch: when set (ISO timestamp with zone, e.g.
    # 2026-10-20T00:00:00Z), the pending endpoint also hands out existing
    # vectors embedded before this time, after all new or changed content.
    # A push rewrites the row with created_at=now(), so the backlog drains
    # once and stops. Unset = off. Used to replace the July Samson vectors,
    # which drift from the current query embedder on long texts.
    embed_requeue_before: datetime | None = None

    # Local-only admin bypass token. When the API is run on a developer's
    # machine (NOT on Railway) and this is set, requests carrying
    # `X-Local-Admin-Token: <value>` skip the Clerk gate and resolve as the
    # default admin. Refused whenever RAILWAY_ENVIRONMENT_NAME is set —
    # never an auth path on production. See require_admin in auth.py.
    local_admin_token: str = ""

    # Multi-admin token map: JSON string of {<token>: <email>}. Each token
    # is a long random secret; the matched email becomes the audit identity.
    # Lets collaborators (e.g. Trent on app.stateleg.com) use the cluster
    # review without Clerk. Token gets sent as `X-Admin-Token: <value>`
    # from the cluster-review frontend.
    admin_api_tokens_json: str = ""

    # Comma-separated override for ADMIN_EMAILS. Set on Railway to add
    # collaborators without redeploying. Falls back to the hardcoded
    # set in auth.py when empty.
    admin_emails_csv: str = ""
    # Swipe review (swipe.py): who may give verdicts on the Tal-only decks
    # (rename, entity), and the share of auto names the spot-check deck samples.
    swipe_owner_emails_csv: str = "admin@example.org"
    swipe_spot_rate: float = 0.2

    # Platform API base — for reading committees, legislators, scheduled meetings
    platform_api_base: str = "http://localhost:8000"
    # Shared secret for telling platform-api a cited recap is stored
    # (ai_content/recap_notify.py, header x-stategov-service-token), the same
    # value as platform-api's PLATFORM_SERVICE_TOKEN. Empty or shorter than 32
    # characters = no notification. environment secrets: stateleg-v2 PLATFORM_SERVICE_TOKEN.
    platform_service_token: str = ""
    # Only a recap of a hearing this recent is announced; a backfilled recap
    # of an older hearing is stored and never mailed.
    recap_notify_max_age_days: int = 3

    # Clerk — admin auth (shared with platform)
    clerk_issuer: str = ""
    # More Clerk issuers whose session tokens the reader routes accept, comma
    # separated, same name and meaning as platform-api's CLERK_EXTRA_ISSUERS. A
    # token's unverified `iss` must be one of these or `clerk_issuer` before its
    # JWKS is fetched, so an arbitrary issuer is never trusted.
    clerk_extra_issuers: str = ""
    clerk_secret_key: str = ""
    clerk_api_url: str = "https://api.clerk.com"
    # Shared entitlements service (D20): which Clerk orgs hold firm access.
    # Same names as The Floor's. Unset means reader proposals are refused (503).
    entitlements_api_url: str = ""
    entitlements_service_token: str = ""

    # AssemblyAI
    assemblyai_api_key: str = ""
    # Completion webhook (W106B spec 4.3 step 1). When both are set, every new
    # job asks AssemblyAI to POST this https URL (this API's
    # /internal/assemblyai/webhook) with the secret in a header, and the
    # worker polls that job at once instead of on its next 60 s cycle. The
    # 60 s poll stays as the fallback. The secret is its own value, never the
    # internal service token: AssemblyAI holds it.
    assemblyai_webhook_url: str = ""
    assemblyai_webhook_secret: str = ""
    # Feed AssemblyAI a custom vocabulary (Stage 0 context pack / legislator
    # names + AR committee-procedure phrases) at submit time so it gets those
    # exact tokens right at the source instead of post-editing the cited
    # transcript. Forward-only (affects new transcriptions). Kill switch:
    # ASSEMBLYAI_WORD_BOOST=false.
    assemblyai_word_boost: bool = True
    # Batch ASR speech model (2026-12-15 cloud benchmark: Universal-3 Pro beat
    # Universal-2 on proper-noun recall 98.9% vs 98.0%, cut turn merges by
    # 12.5pp, and unlocks up to 1,000 keyterms). Instant rollback:
    # ASSEMBLYAI_SPEECH_MODEL=universal-2.
    assemblyai_speech_model: str = "universal-3-pro"
    # Transcription queue hardening (audit 2026-10-18). Up to this many
    # AssemblyAI jobs run at once, so one slow job no longer serializes the
    # queue. 1 restores the old one-job-at-a-time behavior.
    assemblyai_max_inflight: int = 3
    # A submitted job still not completed after this long (queued, poll errors,
    # unknown status) stops holding its slot: it is cleared and re-submitted
    # up to `assemblyai_timeout_resubmits` times, then marked failed with an
    # `assemblyai_timeout:` error that /internal/retry-failed can reset.
    assemblyai_job_timeout_minutes: int = 180
    assemblyai_timeout_resubmits: int = 1
    # Billing / auth / quota refusals pause NEW submissions for this long
    # instead of failing hearings (they stay `downloaded`). One ERROR line per
    # window, e.g. ASSEMBLYAI_BILLING_BLOCKED.
    assemblyai_block_cooloff_minutes: int = 30
    # Live record (live_feed.py, live_handoff.py). The live service's public feed, e.g.
    # http://localhost:8002. When set, a new hearing the live
    # service heard (at least live_min_final_segments final turns) waits up to
    # live_handoff_wait_minutes for its record to be built from the live words before
    # AssemblyAI batch takes it. Empty turns the live record off.
    live_feed_url: str = ""
    live_min_final_segments: int = 20
    # Lowered from 360 (W106K-B, spec section 4.1): when self-hosted ASR worker is down
    # a live-heard hearing goes to AssemblyAI after 45 minutes, not 6 hours.
    live_handoff_wait_minutes: int = 45
    # Provisional record (live_provisional.py). When > 0 and live_feed_url is set, media-api
    # checks the feed this often and publishes a provisional transcript for each hearing SLIQ
    # reports ended, so readers have it within about a minute instead of after the archive
    # download. 0 turns it off. Only hearings SLIQ dated within the lookback are considered.
    live_provisional_poll_seconds: int = 0
    live_provisional_lookback_days: int = 2

    # The media API's own public origin (https only), e.g.
    # http://localhost:8001. When set, a
    # moment's thumbnail_url is absolute; empty keeps the API-relative path.
    media_public_base_url: str = ""

    # Bunny CDN base — public read for audio segment range requests
    bunny_cdn_base: str = ""

    # OpenRouter — evidence layer LLM calls
    openrouter_api_key: str = ""
    openrouter_model: str = "anthropic/claude-3.5-sonnet"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # LLM chaptering (W4) — default Sonnet 4.6, escalate to Opus 4.8 for long /
    # low-confidence transcripts, never Haiku. Slugs are env-overridable so the
    # exact OpenRouter catalog id can be set without a redeploy.
    chapter_model: str = "anthropic/claude-sonnet-4.6"
    chapter_model_escalation: str = "anthropic/claude-opus-4.8"
    chapter_escalate_hours: float = 4.0  # transcripts longer than this go straight to Opus
    # Dedicated OpenRouter key for chaptering only (small budget, environment secrets
    # stategov-ops). When set, chaptering uses it and nothing else does; when
    # empty, chaptering falls back to openrouter_api_key.
    openrouter_chaptering_api_key: str = ""

    @property
    def chapter_api_key(self) -> str:
        return self.openrouter_chaptering_api_key or self.openrouter_api_key

    # Core AI content (specs/core-ai-content.md): hearing recaps and clip-feed
    # moments. Both use ONLY this key (environment secrets stategov-ops) and share one
    # weekly budget; there is no fallback to any other key. Empty = the pass
    # does nothing.
    openrouter_hearing_recaps_api_key: str = ""
    moments_model: str = "anthropic/claude-sonnet-5.5"
    recaps_model: str = "anthropic/claude-sonnet-5.5"
    # Weekly budgets in USD (spec rule 6). The session budget applies while
    # platform-api's /api/sessions/calendar says a session is meeting.
    hearing_recaps_budget_interim_usd: float = 2.0
    hearing_recaps_budget_session_usd: float = 8.0
    # Moments: per-hearing cap carried over from the legacy generator.
    moments_max_per_hearing: int = 8
    # Moments: 'live' writes hearing_moments (tagged source='core'); 'off'
    # skips the moments half of the pass.
    moments_core_mode: str = "live"
    # Recaps only go this far back (the backfill floor). Moments have no floor.
    recaps_backfill_days: int = 30
    # Hearings older than this many days are backfill. Backfill may spend only
    # ai_content_backfill_share of the week's budget, so hearings that arrive
    # later in the week still have room: the moments backlog otherwise spends the
    # whole interim budget in the first hours of each Monday.
    ai_content_recent_days: int = 14
    ai_content_backfill_share: float = 0.5
    # Legislative jurisdictions the pass covers (comma list). LOCAL (The Docket)
    # is excluded by rule, whatever this says.
    ai_content_jurisdictions: str = "AR"

    # SpeechBrain ECAPA-TDNN cache dir; lazy-downloaded on first use
    ecapa_model_dir: str = "./models/ecapa-tdnn"

    # Text-evidence speaker-attribution pass (M1). Three modes:
    #   'off'    — short-circuit, the pass never runs.
    #   'shadow' — compute findings + persist telemetry to post_processing_flags,
    #              but inject NOTHING (no candidates, no external_speakers writes).
    #   'live'   — also upsert externals + inject SUGGEST candidates into pending
    #              review-queue rows. Only flip to 'live' after the read-side
    #              hydration/confirm/reject + stategov-app render changes ship.
    # Default 'shadow': safe to deploy, gathers real yield before surfacing.
    evidence_pass_mode: str = "shadow"

    # Evidence AUTO-ATTRIBUTION (writes a name with no human click). Separate
    # from evidence_pass_mode (suggestions). Only chair-recognition findings that
    # pass the unique-roster + 1:1-label gate are eligible; they write
    # source_method='evidence' (loses to voice_match + manual, reversible),
    # marked tier='unverified' (chair alone, ~79% precise) or 'agreement' (a
    # voiceprint concurs). Self-intro NEVER auto-attributes (ASR garbles spoken
    # names). off | shadow (count only, no writes) | live. Default 'shadow'.
    evidence_attribute_mode: str = "shadow"
    # Confidence stamped on a chair-only (unverified) auto-attribution — the
    # measured backward precision of the gated chair signal. Tunable via env.
    evidence_unverified_confidence: float = 0.79

    # Runner-up ambiguity gate for the unsupervised re-match loop (worker + CLI).
    # The top profile must beat the next-best by at least this much cosine or the
    # label is left for human review. NOW CALIBRATED: 0.05 let through wrong names
    # in the 18-hearing validation, because a cluster whose true speaker is not
    # enrolled still beats the runner-up by a small amount. Raised to match
    # voice_match_margin. Tune via REMATCH_MARGIN; 0 disables the gate.
    rematch_margin: float = 0.30

    # Cosine bar a voice match must clear to AUTO-attribute a speaker. Above it,
    # voice claims the label; below it the label falls to the text-evidence
    # (chair-recognition / self-intro) pass and the human review queue. Raised
    # from the old hardcoded 0.75 so procedure wins unless voice is extremely
    # confident (Tal, 2026-06-23). Applies to both ingest and the unsupervised
    # re-match sweep. Tune via VOICE_MATCH_THRESHOLD without a redeploy.
    voice_match_threshold: float = 0.82

    # Runner-up gate on the AUTO-attribute path (ingest + re-match), now
    # calibrated rather than guessed. Measured over 18 hearings against 2,628
    # human-labelled segments: at threshold 0.82 with NO margin the auto-writer
    # was 77.8% precise (6 wrong names in 27 assignments). Adding margin >= 0.30
    # and refusing unverified profiles took it to 88.9%. 0.30 is also where the
    # held-out two-way sweep peaked (99.96% over 15,004 pairs).
    # Set to 0 to disable, VOICE_MATCH_MARGIN to tune.
    voice_match_margin: float = 0.30

    # Refuse to auto-attribute using a profile that has never been checked against
    # its own namesake's independently-labelled speech in a different hearing.
    # Three of the 27 checkable profiles turned out to be a different person
    # entirely (+0.042, +0.143, +0.282 against a genuine level of ~+0.75), and one
    # of them matched a real cluster at 0.910 — above the auto-attribute bar. 98
    # of 125 profiles have never been checked at all. See
    # scripts/verify_profiles.py.
    voice_require_verified_profiles: bool = True

    # Whether v1 (one ECAPA centroid per diarization label) may write names onto
    # segments as source_method 'voice_match'. Off since 2026-10-25 (TAL-37): a
    # label-level match puts one name on every turn of a label, and on the
    # earlier app fixture 65 of 104 corrected turns were wrong v1 names. Speaker
    # ID v2 names turns one at a time and is the only automatic namer. With this
    # off, a v1 match still runs, but only as a candidate on the label's review
    # row, and the trickle re-match resolves nothing. Turn it on (V1_WRITE_NAMES=1)
    # only to restore the old behaviour.
    v1_write_names: bool = False

    # Minimum internal agreement among a candidate enrollment's own embeddings
    # before it may become a voiceprint. Jeff Wardlaw's profile was a single
    # 293-second span whose two embeddings agreed at +0.212 — a diarization blob
    # holding several voices — and it poisoned every comparison involving him.
    # Genuine same-speaker agreement on this corpus averages +0.752.
    enrollment_min_coherence: float = 0.45

    # Speaker-ID v2 (per-turn fusion of text cues, an LLM transcript reader and
    # voice; speakers/v2/). off | shadow | live. 'shadow' writes ONLY its own
    # tables (speaker_v2_turns, voice_library_v2) plus telemetry in
    # post_processing_flags["speaker_v2"]; it never touches transcript_segments,
    # the review queue or voice_profiles. 'live' (speakers/v2/live.py) also names
    # still-unknown segments at the auto tier and suggests on the review queue;
    # it needs migration 0025 and Tal's go. Default 'off' so deploying is inert.
    speaker_v2_auto_verify_mode: str = "shadow"  # off | shadow | live
    speaker_v2_visual_ocr_mode: str = "off"  # off | shadow | live
    speaker_v2_visual_ocr_model: str = "google/gemini-3.8-flash"
    speaker_v2_visual_ocr_max_frames: int = 16
    speaker_v2_visual_ocr_modal_app: str = "stategov-asr-bench"
    speaker_v2_mode: str = "off"
    # In live mode, auto-tier v2 names also replace v1 voice_match / evidence
    # names (never manual or mixed), keeping what they replaced so
    # `live --revert` restores it; where v2 abstains the v1 name stays. Same
    # path as the backfill's --replace-v1 (Tal approved 2026-10-21). Default off.
    speaker_v2_replace_v1: bool = False
    # The v2 transcript reader's model (OpenRouter id). Text only; no audio or
    # voice vectors are ever sent.
    speaker_v2_llm_model: str = "anthropic/claude-haiku-5.5"
    # Dedicated OpenRouter key for the speaker ID v2 reader (environment secrets
    # stategov-ops). Empty = fall back to openrouter_api_key.
    openrouter_speakers_api_key: str = ""
    # Which service runs the v2 reader: 'openrouter' (prod) or 'claude_cli', which
    # shells out to a logged-in `claude -p` (same prompt, same model family) for
    # backfills on our own machines when OpenRouter has no credit. Never on
    # Railway: the reader refuses claude_cli there.
    speaker_v2_reader: str = "openrouter"
    speaker_v2_claude_bin: str = "claude"
    speaker_v2_claude_model: str = "haiku"
    # v2 chair step: name the presiding officer from procedural turns when two
    # independent sources agree. chair_role lets the committee roster's chair /
    # co-chair role count as one of those sources (Tal approved both 2026-10-18).
    speaker_v2_chair: bool = True
    speaker_v2_chair_role: bool = True
    # Interim roster for the chair step: a hearing with no session-scoped roster
    # and no agenda member block reads its meeting committee's roster in this
    # session (ArkLeg's current one, e.g. "2026F"), but only for hearings on or
    # after speaker_v2_interim_from (ISO date, the day after the last session
    # ended). ArkLeg keeps no officer history, so an older hearing may have had
    # other officers. Both empty = off.
    speaker_v2_interim_session: str = ""
    speaker_v2_interim_from: str = ""
    # Resume sweep: a matched hearing whose transcript was written on or after
    # this ISO date and was never named by a finished v2 run (a worker restart
    # cut it off) gets the v2 pass again. The default is the day v2 went live;
    # older hearings were left to the backfill on purpose. Empty = off.
    speaker_v2_resume_since: str = "2026-10-19"
    # v2 mixed-turn guard: unname a turn when >= 30% of its 8 s windows sound
    # clearly like someone else (a diarization merge). On: it only ever removes
    # names (b5 adjudication: 8 of 8 flagged turns were real merges).
    speaker_v2_mixed_guard: bool = True

    # Segment boundary repair (speakers/segment_repair.py): moves words that bled
    # across a speaker change (the end of one turn glued to the start of the
    # next) to the neighbouring speaker, using stored word times and our own
    # audio. off | shadow | live. 'shadow' only writes proposed cuts to
    # post_processing_flags["segment_repair"]. 'live' splits segments the way the
    # admin split does; moved pieces stay unnamed and are never enrolled.
    # Hearings with any human speaker verdict are skipped. Default 'off'.
    segment_repair_mode: str = "off"
    # Where the segmentation-3.0 ONNX model is cached (downloaded once, hash-checked).
    segment_model_dir: str = "./models/segmentation"

    # Disable public /docs, /redoc, /openapi.json by default in production.
    enable_openapi_docs: bool = False

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "https://app.stategov.io",
            "https://app.stateleg.com",
        ]
    )
    cors_origin_regex: str = (
        r"http://[^/]+:\d+"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
