# Autonomous March-gap sprint: implementation plan

> **For agentic workers:** executed inline with superpowers:executing-plans (Toghrul chose autonomous execution on 2026-11-23). Steps use checkbox syntax.

**Goal:** test, in priority order, whether B3_h56 can be improved on the public-window regime (the 11-day March 2026 holiday block, 27/28 holidays, and extra trains) without regressing the core trains or the cold-start guardrails. Build an audited challenger file only if a hypothesis passes its pre-registered rule.

**Architecture:** every hypothesis is an opt-in `cfg` flag on `b3_level_profile`. The default config must stay bit-identical to the champion. One runner scores all configs under protocol v3 and appends to the ledger and to `reports/phase3_h15.md`. Pre-registration is committed before the first score.

**Tech stack:** Python, pandas and numpy (uv). No GBM in this sprint.

**Spec:** the session goal of 2026-11-23 (handoff §Public LB), `specs/validation_protocol.md` v3, AGENTS.md §3/§9, and the diagnostics in `scripts/diag_march_gap.py` → `logs/diag_march_gap.txt`.

## Global constraints
- Information cutoff is 2026-03-01. Features come only from the row's own columns, `hist`, and the official calendar (D2). No test-schedule features (H8 is banned).
- `free -h` before each run. Two threads at most. Peak RSS stays under 1 GB.
- Branch `exp/autonomous-march`. `master` only moves by fast-forward after Toghrul agrees. Agents never upload or select finals.
- Runner failures go to `logs/autonomous_errors.log` with the traceback, then `git restore` to the last commit.

## What the diagnostics changed (logs/diag_march_gap.txt, read before any score)
1. **Public LB ≈ F1_early.** For B3_h56, F1_early is 0.1380 and the public score is 0.1391. The validation was not wrong. F1_early and the holiday rows of F1 and F2 are the right proxies.
2. **The public window puts 25.7% of its trip weight on `long_mid` days.** All 9 interior days of the 11-day block (20–30 Mar 2026) share one `(direction, long_mid)` factor. History has no block longer than 7 days.
3. **Direction asymmetry inside Novruz 2025.** Qazax→Bakı was over-predicted early in the block (03-21: +0.17) and under-predicted late (03-25: −0.14). That fits the mechanism: people leave Baku at the start of a block and come back at the end.
4. **27/28 have no holiday history.** The route started 2026-01-12 and has seen no long block, so every holiday factor for 27/28 is 1.0. They carry 30% of the test weight.
5. **H5 premise fails.** On normal days, the dow-adjusted ratio of 731–734 with and without an extra train is 1.003/1.005, 0.998/1.002, 0.981/1.023 and 0.999/0.998, which is no suppression. On holiday days it is noisy in both directions.

## Queue (ranked by expected value on the public and private windows)
| # | ID | Change (cfg flag) | Evidence folds |
|---|---|---|---|
| A1 | H15a `hol_scheme="half"` | split `long_mid` into `long_mid_h1` and `long_mid_h2` by block position, rel = pos/(len−1): h1 if rel < 0.5, else h2 | holiday rows of F1 and F2, F1_early |
| A2 | H15b `hol_pool=True` | direction holiday factor shrunk toward the pooled daytype factor rather than toward 1; unseen directions get the pooled factor | CS-QZ, CS-QB (cold routes over real holidays), F1/F2 holiday rows |
| A12 | H15ab | both | diagnostic unless both components pass |
| B | H5 `extra_level=False` | regular-train trips on normal days with an extra train get zero weight in the level estimate | standard v3 rule. Expected null |
| C | `half_life` 42 / 70 | recency sweep around 56 | standard v3 rule, core subsets. Post-hoc tuning, so the bar is higher |

Not testable, not run: separate treatment for the "deep middle" of an 11-day block. No historical block has days at least 3 days from both ends except one day per year, so any setting would be unvalidated guessing.

## Tasks

### Task 1: holiday scheme and pooled factor in B3
**Files:** create `src/ady/holiday.py`; modify `src/ady/baselines.py` (`b3_level_profile`); test `tests/test_h15_holiday.py`.
**Interfaces:** `daytypes(scheme: str = "base") -> pd.Series` (date-indexed daytype labels from `calendar_table()`). `b3_level_profile` reads `cfg["hol_scheme"]` (default "base"), `cfg["hol_pool"]` (default False) and `cfg["extra_level"]` (default True).
- [ ] Tests: the default cfg is bit-identical to the champion on the F1 and F4 splits. On the "half" scheme, 2026-03-21…24 is `long_mid_h1`, 2026-03-25…29 is `long_mid_h2`, and 03-20 and 03-30 stay first/last. With `hol_pool`, an unseen direction gets a holiday factor ≠ 1 on `long_mid`. D2: shuffled, subset and single-row predictions are equal. Label-blind: changing `rows.occupancy` does not change predictions.
- [ ] Implement, run `uv run pytest -q`, commit.

### Task 2: runner `scripts/run_phase3_h15.py`
Configs: B3_h56, H15a, H15b, H15ab, H5, B3_h42, B3_h70. Writes the scores table, the paired bootstrap (2000 resamples, seed 0) on the standard cells plus `F1_hol`, `F2_hol`, `F12_hol` (pooled warm holiday rows), `F1_early`, the core subsets and each CS scenario, a determinism rerun, the test exposure by group and daytype (aggregates only), ledger rows and report §2.
- [ ] Run it, check that determinism and the bit-identity flags are True, commit the results.

### Task 3: verdicts, then build a candidate only if one is PROMOTED
- [ ] Apply the pre-registered rules in `reports/phase3_h15.md` §1. Write F-37…, update the hypotheses table, the handoff and the decision memo.
- [ ] If anything is PROMOTED: add it to `CANDIDATES` in `make_submission.py`, build the file, and run the D2/format/determinism audit. Commit. Do not upload.

## Review focus
- The 11-day block's position labels for dates outside history (2026): covered by the Task 1 calendar test.
- A direction with no holiday history (27/28): covered by the Task 1 unseen-direction test.
- The default config drifting from the champion: covered by the Task 1 bit-identity test.
- Row dependence through the pooled factor (it must come from `hist` only): covered by the D2 test.
- Multiple comparisons across 6 configs: the decision rules are fixed in §1 before scoring, and C has the stricter bar.
