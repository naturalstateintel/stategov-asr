"""Core AI content for hearings (specs/core-ai-content.md).

Two products, generated once here and read by every app:

- moments: the ranked clip-feed moments (ported from stategov-app's daily
  job; same trust gates, same `hearing_moments` contract).
- recaps: a short neutral account of a hearing where every sentence cites the
  transcript segments it came from.

Both use only OPENROUTER_HEARING_RECAPS_API_KEY and share one weekly budget
(`budget.py`). The worker runs `sweep.run_sweep` as a throttled trickle pass;
`handoff.py` is the daily check that every eligible hearing got moments.
"""
