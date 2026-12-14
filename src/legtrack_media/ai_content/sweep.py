"""The AI content sweep: moments and cited recaps for finished hearings.

Run by the media worker as a throttled trickle pass, and by hand:

    uv run python -m legtrack_media.ai_content.sweep            # dry run
    uv run python -m legtrack_media.ai_content.sweep --apply --limit 3
    uv run python -m legtrack_media.ai_content.sweep --apply --hearing <uuid>

Selection, newest first: visible legislative hearings (never LOCAL) that are
matched or reviewed, have a playable video and transcript segments, and are a
real proceeding (no Boys State or mock sessions). A hearing needs moments when
it has none from any source (forward-only, so the core never duplicates the
legacy job) and needs a recap when it has none and is inside the backfill
window. Each outcome is recorded in post_processing_flags["ai_content"], so a
hearing the gate emptied is not paid for twice.

Budget: before every model call the upper-bound estimate must fit under the
week's remaining budget; otherwise the sweep stops and nothing is written. A
hearing older than ai_content_recent_days is backfill and must fit under
ai_content_backfill_share of the budget, so new hearings keep the rest.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import and_, exists, false, not_, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from .. import stages
from ..config import get_settings
from ..db import session_scope
from ..models import (
    LOCAL_JURISDICTION,
    Hearing,
    HearingChapter,
    HearingMoment,
    HearingRecap,
    TranscriptSegment,
)
from . import budget, moments, recap_notify, recaps
from .llm import Complete, estimate_usd, openrouter_complete
from .transcript import PromptTranscript, load_prompt_transcript

log = logging.getLogger("media.ai_content")

READY_STATUSES = ("matched", "reviewed")
FLAG_KEY = "ai_content"
# A product status that ends the work for that hearing. 'failed' retries until
# MAX_ATTEMPTS, then becomes terminal too.
TERMINAL = {"stored", "gated_out", "non_official", "no_segments", "superseded_legacy"}
MAX_ATTEMPTS = 3
# One sweep at a time across every worker instance: during a deploy the old
# and new containers overlap, and both would pay for the same hearing.
SWEEP_LOCK_KEY = 0x41494354  # "AICT"


def jurisdictions() -> list[str]:
    raw = get_settings().ai_content_jurisdictions
    return [j.strip().upper() for j in raw.split(",") if j.strip() and j.strip().upper() != LOCAL_JURISDICTION]


def _done(flags: dict | None, product: str) -> bool:
    st = ((flags or {}).get(FLAG_KEY) or {}).get(product) or {}
    status = st.get("status")
    if status in TERMINAL:
        return True
    return status == "failed" and int(st.get("attempts") or 0) >= MAX_ATTEMPTS


def _flag_pending(product: str):
    """SQL: the hearing has no terminal status for `product` yet."""
    p = f"hearings.post_processing_flags->'{FLAG_KEY}'->'{product}'"
    return text(
        f"(({p}->>'status') IS NULL OR (({p}->>'status') = 'failed' "
        f"AND COALESCE(({p}->>'attempts')::int, 0) < {MAX_ATTEMPTS}))"
    )


async def select_candidates(db: AsyncSession, limit: int, today: date | None = None) -> list[Hearing]:
    s = get_settings()
    today = today or datetime.now(UTC).date()
    recap_floor = today - timedelta(days=s.recaps_backfill_days)
    has_moments = exists().where(HearingMoment.hearing_id == Hearing.id)
    has_recap = exists().where(HearingRecap.hearing_id == Hearing.id)
    has_segments = exists().where(TranscriptSegment.hearing_id == Hearing.id)
    needs_moments = and_(not_(has_moments), _flag_pending("moments"))
    if s.moments_core_mode != "live":
        needs_moments = false()
    needs_recap = and_(not_(has_recap), Hearing.date >= recap_floor, _flag_pending("recap"))
    stmt = (
        select(Hearing)
        .where(
            Hearing.superseded_by_hearing_id.is_(None),
            Hearing.jurisdiction.in_(jurisdictions()),
            Hearing.ingest_status.in_(READY_STATUSES),
            Hearing.video_url.is_not(None),
            has_segments,
            or_(needs_moments, needs_recap),
        )
        .order_by(Hearing.date.desc().nullslast(), Hearing.ingest_status_at.desc())
        .limit(limit)
    )
    return list((await db.execute(stmt)).scalars())


async def set_status(db: AsyncSession, hearing_id: uuid.UUID, product: str, status: str, **detail) -> None:
    """Merge one product's status into post_processing_flags without
    clobbering any other pass's keys."""
    cur = (
        await db.execute(
            text(f"SELECT post_processing_flags->'{FLAG_KEY}'->'{product}' FROM hearings WHERE id=:id"),
            {"id": hearing_id},
        )
    ).scalar_one_or_none() or {}
    attempts = int(cur.get("attempts") or 0) + (1 if status == "failed" else 0)
    patch = {product: {"status": status, "at": datetime.now(UTC).isoformat(), "attempts": attempts, **detail}}
    await db.execute(
        text(
            "UPDATE hearings SET post_processing_flags = COALESCE(post_processing_flags, '{}'::jsonb) "
            "|| jsonb_build_object(CAST(:key AS text), COALESCE(post_processing_flags->CAST(:key AS text), '{}'::jsonb) || CAST(:patch AS jsonb)) "
            "WHERE id=:id"
        ),
        {"key": FLAG_KEY, "patch": json.dumps(patch), "id": hearing_id},
    )


@dataclass
class SweepResult:
    considered: int = 0
    moments_stored: int = 0
    recaps_stored: int = 0
    gated_out: int = 0
    failed: int = 0
    skipped: int = 0
    budget_stopped: bool = False
    spent_usd: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "notes"}


class BudgetStopError(Exception):
    pass


async def _call(
    complete: Complete,
    *,
    task: str,
    model: str,
    hearing_id: uuid.UUID,
    transcript: str,
    instruction: str,
    max_tokens: int,
    result: SweepResult,
    backfill: bool = False,
):
    """One budgeted model call. Checks the estimate first, records the actual
    cost in its own transaction (the ledger survives a later failure). A
    backfill call must fit under the backfill share of the budget."""
    async with session_scope() as db:
        state = await budget.load_state(db)
    est = estimate_usd(model, len(transcript) + len(instruction), max_tokens)
    share = get_settings().ai_content_backfill_share if backfill else 1.0
    if not state.can_spend(est, share):
        log.warning(
            "ai content: weekly %sbudget stops the sweep (%s, spent %.4f of %.2f, next call up to %.4f)",
            "backfill " if backfill else "", state.season, state.spent_usd, state.limit_usd * share, est,
        )
        raise BudgetStopError
    out = await complete(model, transcript, instruction, max_tokens)
    async with session_scope() as db:
        await budget.record(
            db, task=task, model=out.model, hearing_id=hearing_id, cost_usd=out.cost_usd,
            prompt_tokens=out.prompt_tokens, completion_tokens=out.completion_tokens,
        )
    result.spent_usd += out.cost_usd
    return out


@dataclass
class _RecapPass:
    model: str
    parsed: bool
    sentences: list[dict]
    meta: recaps.RecapMeta
    gaps: list[str]
    repaired: bool
    repair_attempted: bool = False
    budget_stopped_after_first: bool = False


async def _generate_recap(
    complete: Complete, hearing: Hearing, pt: PromptTranscript, chapters: list[HearingChapter],
    limits: recaps.RecapBudget, result: SweepResult, backfill: bool,
    *, effective_duration_ms: int | None, last_seg_end_ms: int | None,
) -> _RecapPass:
    async def propose(instruction: str, *, repair: bool = False) -> _RecapPass:
        out = await _call(
            complete, task="recap_repair" if repair else "recap",
            model=get_settings().recaps_model, hearing_id=hearing.id,
            transcript=pt.text, instruction=instruction,
            max_tokens=recaps.MAX_OUTPUT_TOKENS, result=result, backfill=backfill,
        )
        parsed = moments.parse_json_loose(out.text)
        if parsed is not None and not isinstance(parsed.get("sentences"), list):
            parsed = None
        sentences, meta = recaps.gate_recap(
            pt.segments, parsed, pt.title, max_sentences=limits.hard_max,
        )
        gaps = recaps.find_coverage_gaps(
            meta.survivors, chapters, effective_duration_ms, last_seg_end_ms=last_seg_end_ms,
        )
        return _RecapPass(out.model, parsed is not None, sentences, meta, gaps, repair, repair_attempted=repair)

    first = await propose(recaps.recap_instruction(limits, chapters))
    # Skip repair when the first draft is already storable with zero coverage
    # gaps and at most one minor grounding drop (avoid paying a second call for
    # e.g. 9/10 with full coverage on a tight weekly budget).
    if first.parsed and first.sentences and not first.gaps and (
        first.meta.grounding_drops == 0
        or (first.meta.evaluated > 0 and first.meta.kept / first.meta.evaluated >= 0.85)
    ):
        return first

    instruction = recaps.repair_instruction(limits, chapters, first.meta, first.gaps, pt.segments)
    try:
        second = await propose(instruction, repair=True)
    except BudgetStopError:
        if first.sentences:
            # Store the already paid-for valid first draft before stopping the sweep.
            first.repair_attempted = True
            first.budget_stopped_after_first = True
            return first
        raise
    except Exception:
        if not first.sentences:
            raise
        log.exception("ai content: repair failed, keeping valid first recap for %s", hearing.id)
        first.repair_attempted = True
        return first

    first.repair_attempted = True
    if not first.sentences:
        # If pass 1 parsed cleanly (gated_out) and repair was unparseable, keep
        # pass 1's gated_out outcome instead of retrying 3x as `failed`.
        if first.parsed and not second.parsed:
            return first
        return second

    if not second.sentences:
        return first

    # Prefer fewer uncovered chapters inside gaps, then fewer gap blocks, then
    # more grounded sentences — while refusing a thin repair that slashes count.
    f_uncov = recaps.gap_chapter_count(first.gaps)
    s_uncov = recaps.gap_chapter_count(second.gaps)
    min_acceptable_kept = max(recaps.MIN_KEPT, first.meta.kept - 1) if s_uncov < f_uncov else first.meta.kept
    if second.meta.kept >= min_acceptable_kept and (
        s_uncov, len(second.gaps), -second.meta.kept
    ) < (f_uncov, len(first.gaps), -first.meta.kept):
        return second
    return first


async def process_hearing(hearing: Hearing, complete: Complete, result: SweepResult, *, force: bool = False) -> None:
    s = get_settings()
    async with session_scope() as db:
        has_m = (await db.execute(select(exists().where(HearingMoment.hearing_id == hearing.id)))).scalar()
        has_r = (await db.execute(select(exists().where(HearingRecap.hearing_id == hearing.id)))).scalar()
        floor = datetime.now(UTC).date() - timedelta(days=s.recaps_backfill_days)
        want_moments = s.moments_core_mode == "live" and not has_m and (force or not _done(hearing.post_processing_flags, "moments"))
        want_recap = not has_r and (force or (
            hearing.date is not None and hearing.date >= floor and not _done(hearing.post_processing_flags, "recap")
        ))
        if not (want_moments or want_recap):
            result.skipped += 1
            return
        if moments.is_non_official(hearing.title):
            for product, wanted in (("moments", want_moments), ("recap", want_recap)):
                if wanted:
                    await set_status(db, hearing.id, product, "non_official")
            result.skipped += 1
            return
        pt = await load_prompt_transcript(db, hearing)
        chapters = list((await db.execute(
            select(HearingChapter).where(HearingChapter.hearing_id == hearing.id).order_by(HearingChapter.idx)
        )).scalars())
    if not pt.segments:
        async with session_scope() as db:
            for product, wanted in (("moments", want_moments), ("recap", want_recap)):
                if wanted:
                    await set_status(db, hearing.id, product, "no_segments")
        result.skipped += 1
        return

    tag = f"{hearing.id} ({hearing.date} {hearing.title!r})"
    recent_floor = datetime.now(UTC).date() - timedelta(days=s.ai_content_recent_days)
    backfill = hearing.date is None or hearing.date < recent_floor

    if want_moments:
        try:
            out = await _call(
                complete, task="moments", model=s.moments_model, hearing_id=hearing.id,
                transcript=pt.text, instruction=moments.MOMENTS_JSON_INSTRUCTION,
                max_tokens=moments.MAX_OUTPUT_TOKENS, result=result, backfill=backfill,
            )
            parsed = moments.parse_json_loose(out.text)
            gated, meta = moments.gate_moments(pt.segments, parsed, s.moments_max_per_hearing)
            async with session_scope() as db:
                if parsed is None:
                    await set_status(db, hearing.id, "moments", "failed", error="unparseable")
                    result.failed += 1
                elif not gated:
                    await set_status(db, hearing.id, "moments", "gated_out", gate=meta.line())
                    await stages.record(db, hearing.id, "moments_done", detail={"status": "gated_out"})
                    result.gated_out += 1
                else:
                    # Re-check under this transaction: if the legacy job wrote
                    # moments meanwhile, keep its set (no duplicates).
                    if (await db.execute(select(exists().where(HearingMoment.hearing_id == hearing.id)))).scalar():
                        await set_status(db, hearing.id, "moments", "superseded_legacy")
                    else:
                        for i, m in enumerate(gated):
                            db.add(HearingMoment(
                                hearing_id=hearing.id, idx=i, start_ms=m.start_ms, end_ms=m.end_ms,
                                seg_start_idx=m.seg_start_idx, seg_end_idx=m.seg_end_idx,
                                title=m.title, kind=m.kind, bill=m.bill, disposition=m.disposition,
                                quote=m.quote, legislator_id=m.legislator_id,
                                external_speaker_id=m.external_speaker_id,
                                speaker_confidence=m.speaker_confidence, source_method=m.source_method,
                                score=m.score, why=m.why, model=out.model, source="core",
                            ))
                        await set_status(db, hearing.id, "moments", "stored", count=len(gated),
                                         gate=meta.line(), prompt=moments.PROMPT_VERSION)
                        await stages.record(
                            db, hearing.id, "moments_done", detail={"status": "stored", "count": len(gated)}
                        )
                        result.moments_stored += 1
            log.info("ai content: moments %s: %s", meta.line(), tag)
        except BudgetStopError:
            raise
        except Exception as exc:
            log.exception("ai content: moments failed: %s", tag)
            async with session_scope() as db:
                await set_status(db, hearing.id, "moments", "failed", error=f"{type(exc).__name__}: {exc}"[:200])
            result.failed += 1

    if want_recap:
        last_seg_end_ms = max((seg.end_ms for seg in pt.segments.values()), default=0) or None
        effective_duration_ms = hearing.duration_ms or last_seg_end_ms
        limits = recaps.recap_budget(effective_duration_ms, chapters)
        stored_bills: list[str | None] | None = None
        sentences: list[dict] = []
        stop_after_store = False
        try:
            draft = await _generate_recap(
                complete, hearing, pt, chapters, limits, result, backfill,
                effective_duration_ms=effective_duration_ms, last_seg_end_ms=last_seg_end_ms,
            )
            stop_after_store = draft.budget_stopped_after_first
            sentences = draft.sentences
            meta = draft.meta
            detail = dict(
                gate=meta.line(), prompt=recaps.PROMPT_VERSION, tier=limits.tier,
                repaired=draft.repaired, repair_attempted=draft.repair_attempted,
                coverage_gaps=len(draft.gaps), chapters=len(chapters),
            )
            async with session_scope() as db:
                if not draft.parsed:
                    await set_status(db, hearing.id, "recap", "failed", error="unparseable", **detail)
                    result.failed += 1
                elif not sentences:
                    await set_status(db, hearing.id, "recap", "gated_out", **detail)
                    result.gated_out += 1
                elif (await db.execute(select(exists().where(HearingRecap.hearing_id == hearing.id)))).scalar():
                    log.info("ai content: recap already stored, keeping it: %s", tag)
                else:
                    db.add(HearingRecap(
                        hearing_id=hearing.id, sentences=sentences, model=draft.model,
                        prompt_version=recaps.PROMPT_VERSION, dropped=meta.proposed - meta.kept,
                    ))
                    await set_status(db, hearing.id, "recap", "stored", **detail)
                    result.recaps_stored += 1
                    # The measures this hearing's chapters and moments name, for the hand-off below.
                    stored_bills = [c.bill for c in chapters] + list((await db.execute(
                        select(HearingMoment.bill).where(HearingMoment.hearing_id == hearing.id)
                    )).scalars())
            log.info("ai content: recap %s: %s", meta.line(), tag)
        except BudgetStopError:
            raise
        except Exception as exc:
            log.exception("ai content: recap failed: %s", tag)
            async with session_scope() as db:
                await set_status(db, hearing.id, "recap", "failed", error=f"{type(exc).__name__}: {exc}"[:200])
            result.failed += 1
        if stored_bills is not None:
            # Committed: tell platform-api, which delivers it to the people covering the hearing.
            await recap_notify.notify_recap_ready(hearing, sentences, stored_bills)
        if stop_after_store:
            raise BudgetStopError


def default_complete() -> Complete | None:
    s = get_settings()
    key = s.openrouter_hearing_recaps_api_key
    if not key:
        return None
    return openrouter_complete(key, s.openrouter_base_url)


async def run_sweep(
    limit: int = 3,
    *,
    hearing_id: uuid.UUID | None = None,
    complete: Complete | None = None,
    apply: bool = True,
    force: bool | None = None,
) -> SweepResult:
    result = SweepResult()
    complete = complete or default_complete()
    if complete is None:
        # Rule 8: silent to users, loud to us.
        log.error("ai content: OPENROUTER_HEARING_RECAPS_API_KEY is not set; sweep skipped")
        result.notes.append("no key")
        return result
    async with session_scope() as lock_db:
        # Transaction-scoped, so it is released when the sweep ends or the
        # connection drops.
        got = (await lock_db.execute(text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": SWEEP_LOCK_KEY})).scalar()
        if not got:
            result.notes.append("another sweep is running")
            return result
        await _sweep_locked(
            result, limit, hearing_id, complete, apply,
            force=(hearing_id is not None) if force is None else force,
        )
    return result


def fast_path_eligible(h: Hearing | None) -> bool:
    """The sweep's own selection rules (select_candidates) for one hearing."""
    return (
        h is not None
        and h.superseded_by_hearing_id is None
        and h.jurisdiction in jurisdictions()
        and h.ingest_status in READY_STATUSES
        and h.video_url is not None
    )


async def run_fast_path(hearing_id: uuid.UUID, *, complete: Complete | None = None) -> SweepResult:
    """Moments and recap for one hearing right after its speakers are named
    (W106B spec 4.3 step 3), instead of on the next 15-minute sweep.

    Same rules and budget as the sweep, never forced: a hearing the sweep
    would skip (LOCAL, no video, already done or gated out) is skipped here
    too. When another sweep holds the lock this does nothing; that sweep or
    the next one takes the hearing, newest first."""
    async with session_scope() as db:
        h = (await db.execute(select(Hearing).where(Hearing.id == hearing_id))).scalar_one_or_none()
        has_segments = (
            await db.execute(select(exists().where(TranscriptSegment.hearing_id == hearing_id)))
        ).scalar()
    if not fast_path_eligible(h) or not has_segments:
        result = SweepResult()
        result.notes.append("not eligible")
        return result
    return await run_sweep(1, hearing_id=hearing_id, complete=complete, force=False)


async def _sweep_locked(
    result: SweepResult,
    limit: int,
    hearing_id: uuid.UUID | None,
    complete: Complete,
    apply: bool,
    *,
    force: bool = False,
) -> None:
    async with session_scope() as db:
        if hearing_id is not None:
            h = (await db.execute(select(Hearing).where(Hearing.id == hearing_id))).scalar_one_or_none()
            if h is None or h.jurisdiction == LOCAL_JURISDICTION:
                result.notes.append("hearing not found or LOCAL")
                return
            hearings = [h]
        else:
            hearings = await select_candidates(db, limit)
    result.considered = len(hearings)
    for h in hearings:
        if not apply:
            log.info("ai content: would process %s (%s %r)", h.id, h.date, h.title)
            continue
        try:
            await process_hearing(h, complete, result, force=force)
        except BudgetStopError:
            result.budget_stopped = True
            break


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Generate hearing moments and cited recaps (dry run by default).")
    p.add_argument("--apply", action="store_true", help="call the model and write results")
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--hearing", type=uuid.UUID, default=None)
    args = p.parse_args()
    res = asyncio.run(run_sweep(args.limit, hearing_id=args.hearing, apply=args.apply))
    print(json.dumps(res.as_dict(), default=str))


if __name__ == "__main__":
    main()
