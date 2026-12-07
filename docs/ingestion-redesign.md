# Ingestion & speaker-attribution redesign

Status: **Phase 0 shipped to `main`.** **Phase 1 built** on branch
`phase1-provenance-turns` (needs migrations 0009 + 0010 and a `backfill_turns` run
before the worker turn-hook / `?shape=turns` go live). Phases 2–4 planned.
Last updated: 2026-06-05.

This is the source of truth for cleaning up the core media ingestion + speaker
pipeline: transcript readability, diarization/cohesion quality, anti-poisoning
enrollment, per-identity reversibility, and multi-body (multi-state/board/commission)
scale.

---

## TL;DR

The reversibility we feared we lacked is mostly already here: **clips are the
immutable source of truth and every centroid write already rebuilds from them.**
The real gaps are smaller than they felt:

1. A reprocess could **clobber human verdicts** (no `source_method` guard). — *fixed, Phase 0*
2. Malformed stored embeddings **crash** centroid/cohesion math. — *fixed, Phase 0*
3. **No attribution provenance** — a `voice_match` segment doesn't record which
   profile produced it, so you can't *find* what to roll back. — *Phase 1*
4. **No cohesion detection** — mixed/merged labels aren't flagged. — *Phase 2*
5. **Wall of text** — raw 1:1 utterances, no turn shaping. — *Phase 1*
6. **No tenant/body dimension** — everything keys on AR `legislator_id`. — *Phase 2 (elevated, build now)*

Every change is an additive/nullable column or a rebuildable cache. No big-bang rewrite.

---

## How the pipeline works today

- **Transcribe** (`transcription.py`): AssemblyAI URL job (`speaker_labels=true`,
  `speakers_expected=20` hardcoded). `utterances_to_segments()` maps each utterance
  **1:1** to a `transcript_segments` row (`source_method='unknown'`). No turn-merging
  or formatting. This is the wall-of-text source.
- **Match** (`worker.py` + `speakers/profiles.py`): per diarization label, extract
  ECAPA 192-dim embeddings → mean centroid → `best_match` cosine vs **all**
  `voice_profiles` (threshold 0.75). Matched → `source_method='voice_match'`;
  unmatched → `speaker_review_queue` (pending) with stored embeddings + top-3 candidates.
- **Review/enroll** (`api/admin.py` + `speakers/enrollment.py`): operator approves /
  corrects / splits (`assign_segments`) / marks mixed. A confirm inserts raw clips into
  `voice_enrollment_clips` and **rebuilds the centroid from all clips**.
- **Backlog re-match** (`rematch.py`): re-runs the matcher over still-pending labels as
  the profile set grows. Touches only pending; never clobbers resolved/human work.

### Data model (the good news)

- `voice_enrollment_clips` keeps the **raw per-clip embedding** per profile →
  centroids are deterministically rebuildable.
- `speaker_confirmations` is an audit log with actions
  `approve|correct|split|skip|undo|mark_mixed`.
- `voice_profiles` is polymorphic (legislator XOR external_speaker).
- Gaps: no centroid version history; `transcript_segments.evidence` does **not**
  record `voice_profile_id`; no cohesion stored; no `body_id` anywhere;
  `speakers_expected`/roster are AR-specific.

### Live data realities (review queue, ~612 labels / ~14k segments)

- 34 labels have **no clean 4–90s turn** (all <4s fragments or >90s blobs).
- 73 labels have ≤3 utterances (too thin for a reliable voiceprint).
- Some `embeddings` rows are stored as a **scalar**, not an array (crash source).
- 119 labels are on hearings where `audio_url != video_url` (A/V timing risk).
- Top candidate kind: 494 weak/none, 91 legislator, 27 external.
- 60 of ~135 AR legislators enrolled; cohesion never computed.

---

## Design principles

1. **Clips are the immutable source of truth.** Centroids and everything derived are
   rebuildable caches.
2. **Additive & nullable.** Every new column/table is nullable; legacy rows and old
   clients are unaffected. Layer 0 (raw utterances) is never rewritten.
3. **Human verdicts are terminal.** They outrank any auto-attribution and survive
   reprocessing.
4. **Observe before automate.** Compute-and-store new signals (cohesion) with automation
   gated off; calibrate against real data before flipping behavior.

---

## Target architecture (layered)

- **Layer 0 — atomic, immutable:** `transcript_segments` stay 1:1 with AssemblyAI
  utterances, keyed on `idx` + `diarization_label`. Every endpoint keeps joining here.
- **Layer 1 — derived display/quality (nullable caches):** a `turn_id` + thin
  `transcript_turns` table groups consecutive same-speaker utterances into reader-sized
  paragraphs; `label_quality` + per-segment cohesion store the intra-label dispersion the
  worker already computes and discards. Both rebuild idempotently (delete-and-recompute,
  same pattern as `recompute_centroid`).
- **Layer 2 — identity + reversibility:** one `recompute_centroid()` helper (**done**,
  Phase 0); full `{voice_profile_id, similarity, model_version}` provenance stamped on
  every `voice_match` → per-identity rollback becomes a **scoped re-match**; clip-level
  quarantine + thin/low-cohesion gates make enrollment hard to poison.
- **Layer 3 — scale seam:** a `body_id` dimension (tenant → body) threaded through
  hearings / voice_profiles / external_speakers and the one matching `WHERE` clause;
  `speakers_expected` + language move to per-body config.

---

## Roadmap

### Phase 0 — Stop the bleeding ✅ (this branch)

- Worker matched-UPDATE guarded with `source_method='unknown'` (no more clobbering human
  verdicts on reprocess).
- `embeddings.coerce_vectors()` + routed through `enrollment` and `rematch` (kills the
  malformed-scalar crash).
- `enrollment.recompute_centroid()` consolidates the 4 copy-pasted rebuilds.
- All 28 media tests green (+6 new `coerce_vectors` cases).

### Phase 1 — Provenance + readability ✅ built (branch `phase1-provenance-turns`)

- Stamp `{voice_profile_id, similarity, model_version, matched_at}` on **every**
  `voice_match` in `worker.py` and `rematch.py`; add an expression index on
  `evidence->>'voice_profile_id'`. → go-forward attributions become rollback-able.
- `speakers/turns.py` (`group_into_turns` + `rebuild_turns_for_hearing`) + nullable
  `turn_id` + `transcript_turns`; backfill the ~14k segments; serve behind `?shape=turns`
  (default raw), merging same-identity adjacent turns but **never** merging across
  `source_method` (keeps the unknown/mixed honesty flag visible). → wall-of-text gone.

### Phase 2 — Cohesion + poison brake + multi-body seam

- `speakers/cohesion.py` (`cohesion_score`, `two_speaker_split`) + nullable
  `label_quality` + per-segment cohesion, **compute-and-store only** (automation off).
  Thin/low-cohesion labels flagged un-auto-attributable. Clip `status`
  (active|quarantined|rejected); centroid reads active-only; undo/cleanup switch from
  hard-delete to quarantine.
- **Multi-body seam (build now, per decision):** `tenants` + `bodies` tables; nullable
  `body_id` on hearings / voice_profiles / external_speakers; backfill all AR rows to one
  seeded "AR General Assembly" body; scope `load_voice_profiles` + `process_one_hearing`
  by `hearing.body_id`; move `speakers_expected`/language to per-body config (kills the
  hardcoded 20). No-op with one body; ready to add a second any day.

### Phase 3 — Per-identity rollback op

- `recompute_profile(profile_id)` = quarantine bad clips → `recompute_centroid` → select
  segments by `evidence->>'voice_profile_id'` → scoped re-match (skipping `manual`).
- `/admin/profiles/{id}/recompute` endpoint (dry-run default). Full confirmation undo.

### Phase 4 — Turn on automation (measure first, each behind a reversible flag)

- Flip cohesion intra-hearing MERGE → SPLIT-FOR-REVIEW → AUTO-SPLIT, one at a time.
- Repoint worker embedding windows from utterances to turns (measure queue-shrink first).
- Shadow-mode trusted-vs-provisional profile tiers, then enforce.

---

## Decisions (locked 2026-06-05)

- **Build multi-tenant/body now**, not when a second body appears. Tal may add a state /
  board / commission any time; the schema + match scoping land in Phase 2. (Still defer
  the heavy infra below.)
- **Rollback is go-forward-only.** New attributions get the provenance stamp; the ~14k
  existing segments are not retro-stamped. *No identified speakers, profiles, clips, or
  attributions are lost* — historical rollback simply uses the existing full re-match path
  instead of the fast indexed one. A best-effort backfill is possible later but risks
  stamping a different profile than the original (centroids have since changed), so it's
  not the default.
- **Observe-first, human-confirm.** Cohesion is compute-and-store; nothing auto-splits or
  auto-merges until calibrated. Human confirmation stays the source of truth.

---

## Do NOT build yet (over-engineering flags)

- Immutable centroid version-chain table — quarantine + recompute already *is* the undo;
  versioning only buys before/after diffing. Defer until someone needs the diff.
- `RosterProvider` plugin system — add `body_id` scoping now; the plugin when body #2 is
  real (all roster access already funnels through `platform.py`).
- Splitting AR into separate Senate/House bodies — keep ONE combined AR body (a senator
  testifying to a House committee shouldn't drop to the queue).
- Enforcing trusted-vs-provisional blind — only 60/135 enrolled; ship log-only shadow
  mode first.
- AUTO-SPLIT before calibration — 2-means on ≤10 low-res vectors will mis-split a diffuse
  single speaker. Compute-and-store → calibrate → split-for-review → auto-split.
- Renaming `Match.legislator_id` → `voice_profile_id` — documented big-blast-radius
  non-goal; buys clarity, not capability.
- Per-tenant databases, RLS, abstracting AssemblyAI — none needed to add a body.

---

## Open questions

- Frontend timeline: who consumes `?shape=turns`? (Decision: build it now regardless.)
- The 119 `audio_url != video_url` hearings — fix the A/V timing offset, or out of scope?
  (Turns inherit the existing offset without worsening it.)
- Trust/accept/quarantine thresholds — calibrate from the live clip distribution in the
  same pass as cohesion thresholds.
