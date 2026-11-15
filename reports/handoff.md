# Handoff: 2026-11-15 (Claude Code, session 1)

## Done
- Phase 0: `specs/competition_intelligence.md`, built from `~/INFO_datarace.md` (captured 2026-11-15).
- Validation design: `specs/validation_protocol.md` (F1 seasonal analog Mar–Jun 2025, F2 Nov 2025–Feb 2026). It is not frozen until the baseline is scored.
- Official metric and submission gate in `src/ady/{metric,submission}.py`. 8 tests pass, including the official √0.5 example.
- Research backlog in `research/hypotheses.md`, and an empty ledger.

## Best validated score / champion
None yet. **The data hasn't been downloaded**: `data/raw/` is empty.

## Failed experiments
None yet.

## Blockers and risks
1. **Data absent.** Download train.csv, test.csv and sample_submission.csv into `data/raw/`.
2. **A1, AI-assistance legality** ("individual participation", "external help"). Toghrul has to decide or ask the organisers.
3. Discussion replies weren't captured (A2 coded post-processing, A3 extra trains, A4 test-schedule features). Paste the thread texts.
4. LB top scores and the daily submission limit weren't captured.

## Next 3 actions
1. With the data in place: write `scripts/audit.py`, which prints aggregates only (schema, missingness, trips per train per month, occupancy distribution by train and direction, segment-key stability across the 2025-06-15 break, train vs test train_n sets).
2. Build the seasonal-naive baseline and the H2 recency-level baseline on F1 and F2, then freeze protocol v1.
3. H1 level × profile decomposition, then H3 holiday features (needs the official 2026 holiday calendar, source dated before 2026-03-01).

## Resume
```
cd ~/Projects/ady-datarace && uv sync && uv run pytest -q
```
