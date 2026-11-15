# Temporal validation protocol (v1, frozen once the baseline is scored)

Change this file only through a dated, versioned entry. Never edit it to make a model look better. Every ledger row records `protocol_version`.

## Principle

Simulate the real situation: standing at cutoff `C`, use only rows with `trip_date < C`, then forecast every trip in `[C, C + 4 months)`. Every history-derived feature (level, profile, same-period-last-year) is computed **as of `C`**. Inside the forecast window, no lag is shorter than the distance to `C`.

## Folds

| Fold | Cutoff C | Validation window | Purpose | Weight |
|---|---|---|---|---|
| F1 | 2025-03-01 | 2025-03-01 … 2025-06-30 | **Seasonal analog** of the real test: Novruz, Ramazan and Qurban bayramı, spring. Split into F1-pub (Mar 1–Apr 15) and F1-priv (Apr 16–Jun 30) | 0.6 |
| F2 | 2025-11-01 | 2025-11-01 … 2026-02-28 | Most recent regime: post-Qazax extension, Gəncə–Qəbələ start, new-year holidays | 0.4 |

**Primary score** = 0.6·F1 + 0.4·F2 (weighted RMSE per fold, from `ady.metric`). Report F1-priv separately, because it mirrors the private LB's horizon of 46–122 days.

**Known caveats.** F1 trains on only about 8.5 months of daily service (from 2024-06-14), which is less than the final model will have, so F1 is pessimistic about the value of history. The 731–734 Qazax extension starts on 2025-06-15, inside F1, so the new Ağstafa–Qazax segment is unseen there. Score F1 with and without those rows. 709/710 run with a reduced consist inside F1 (A9).

**Stacked-cutoff training (for GBMs).** Training examples come from several earlier cutoffs (e.g. monthly cutoffs ≥ 2024-09-01, each paired with its own 4-month window). Every example carries features computed as of its own cutoff plus `horizon_days`, which lets the model learn horizon-dependent shrinkage. A training cutoff plus its window must end on or before the evaluation fold's `C`.

## Acceptance (champion vs challenger)

A challenger replaces the champion only if all of these hold:
1. the primary score improves by more than the noise band (trip-level block bootstrap, 1000 resamples, on the paired score difference: 95% CI of Δ below 0);
2. neither fold gets worse by more than 0.002;
3. it passes the leakage tests (features as of cutoff, no test-derived features unless A4 is resolved);
4. a clean rerun reproduces it within 1e-4.

Public LB is a third, noisy fold: about 280 trips covering only the short horizon. Use it as a sanity check, never as the acceptance criterion.
