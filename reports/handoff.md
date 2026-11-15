# Handoff: 2026-11-15 (Claude Code, session 2, end of Phase 1)

## Done
- Data: the 3 CSVs were copied from `~/Downloads` into `data/raw/` (byte-identical, gitignored). Shapes match the spec exactly. Aggregate audit in `reports/data_audit.md`.
- Organizer replies D1–D4 merged into `specs/competition_intelligence.md` (A2 and A4 resolved). The v3 brief is kept as `specs/ADY_AGENT_HANDOFF_v3.md`.
- Official 2024–2026 calendar in `src/ady/calendar.py`. Folds F1, F3, F2 and F4 in `src/ady/validation.py`. Protocol v2 in `specs/validation_protocol.md`.
- Baselines B0–B3 (`src/ady/baselines.py`) scored by `scripts/run_baselines.py`, giving 13 configs in `experiments/ledger.csv` and the details in `reports/baselines.md`.
- 17 tests pass, including the official metric example, the calendar blocks, fold separation, and **D2 row-independence and label-blindness for B1–B3**.

## Best validated score and champion
**B3_h56** (E008): level × day-of-week × direction-daytype × segment profile, half-life 56 days.
mean3_warm **0.1042**: F1 0.1238, F3 0.0908, F2-warm 0.0981 (F2-all 0.1934 including the 27/28 cold start), F4 0.1603. The core trains 731–734 are at 0.06–0.09.
Equal alternative: **B3_h56_ml2** (E011), mean3_warm 0.1047 but F4 0.1502. It is preferred for 27/28. The difference on mean3_warm is inside the noise.
These are validation scores only. Nothing has been submitted, and none of this is a leaderboard claim.

## Failed or inconclusive
- B1d (daily-service history only) is worse than all history.
- The 709/710 reduced-regime drop (E013) is worse on F3 and F2, and can't be validated.
- The holiday daytype factor is inconclusive (E008 vs E010).
- Protocol v1 (0.6·F1 + 0.4·F2 with extras scored) was dropped. Draft rows are in `experiments/ledger_v2draft.csv`.

## Risks
1. **27/28 is 30% of test trip weight with 7 weeks of volatile history.** The last 2 weeks are at about 0.07 against about 0.2 before, and the school winter-vacation week spiked to 0.39. Only F4 (1 month) validates them.
2. **709/710 has 0.17–0.29 WRMSE** and a regime confound in every fold.
3. Holiday effects for the 11-day Mar 20–30 block are unvalidated. F1 has one spring with shorter blocks.
4. **AI-assisted coding is still unconfirmed (D3), as are competition enrolment and the daily submission limit.** Toghrul must confirm all three before submitting.
5. Weekend-transfer days for fixed holidays aren't encoded (A8).

## Next 3 actions (Phase 2, needs Toghrul's approval)
1. **Treat Gəncə–Qəbələ as a new route:** level from the last N weeks with a horizon-dependent blend, plus a school-vacation feature (May 1–5, end of school on Jun 14). Validate on F4 and a pseudo-new-route test (731–734 right after the extension).
2. **Holiday effects through a GBM on stacked cutoffs** (LightGBM, num_threads=2), with B3 components as features (level, dow factor, profile, block_len, block_pos, days_to/from_long, direction, horizon). Promote only under protocol v2.
3. **709/710:** model them as their own regime (weekend and holiday service only, trainset flag). Measure the full-trainset level from Dec 2025–Feb 2026 history.

## Resume
```
cd ~/Projects/ady-datarace && uv sync && uv run pytest -q
uv run python scripts/run_baselines.py    # ~7 s, ~113 MB peak; appends ledger rows (dedupe if it's only a rerun)
```
