# Temporal validation protocol

## Input note (2026-11-16): calendar v2. Not a protocol change
Folds, metric, weights and promotion criteria are unchanged. The model input `calendar.py` was corrected to calendar **v2** (final audit A-1: official rest days, 20 January, two election days and one working-day override; see `reports/calendar_v2.md`). From this date:
- Comparisons are valid only between runs on the **same calendar version**.
- Ledger rows E001–E046 are calendar v1 and are reproducible with `calendar_table(version="v1")`.
- New rows carry `"calendar": "v2"` in their config.

## v3 (2026-11-16, Phase 2). Current: v2 plus cold-start scenarios and a cold-start gate

Everything in v2 below still applies. Additions (`CS_FOLDS` in `src/ady/validation.py`):

| Scenario | Cutoff → end | Scored | Construction | Analog to |
|---|---|---|---|---|
| CSR | 2024-08-01 → 2024-11-30 | 731–734 | real launch: the trains started 2024-06-14, so they have about 7 weeks of history. The route already had weekend trains 71/72 | train-level cold start |
| CS-QZ-{25-03, 25-07, 25-11} | the F1, F3 and F2 cutoffs | 731–734 | the whole Bakı–Qazax route (every train) keeps only its last 49 days of history | 27/28 in test: daily service with about 50 trips per train |
| CS-QB-{same} | the same cutoffs | 709/710 | Bakı–Qəbələ route truncated the same way. These are weekend trains, so only 14–34 trips | a new route with very little data |

The truncation is applied to the dataset itself (`Fold.data`), so every model, including the stacked GBM's training cutoffs, sees the same scenario. `CS_pool` is the WRMSE over all six CS-* scenarios pooled.

**Cold-start gate.** A challenger must also not be significantly worse (paired trip bootstrap, CI > 0) on F4 or on most CS-QZ scenarios. Reason: 27/28 are 30% of test trip weight. **Caveats:** CS-QB rewards strong shrinkage toward the network mean, because 709/710's level is close to it. 27/28 are far below the mean (about 0.2 against about 0.6). Weigh CS-QZ, which matches 27/28's data volume, above CS-QB. With a single training cutoff, CSR is not a fair test for the stacked GBM.

## v2 (2026-11-15, after the first baseline run)

Implemented in `src/ady/validation.py`. Change it only by adding a dated version entry here.

### Principle
Stand at cutoff `C`, use only rows with `trip_date < C`, and forecast the next window. Every history-derived quantity comes from those rows. Features for a scored row may use **only its own columns, the history, and pre-2026-03-01 external calendars**. No aggregation over other scored rows is allowed (organizer clarification D2). `tests/test_validation.py` enforces this: predictions must not change when other rows are removed or when the target labels are scrambled.

### Scored population
Only train numbers that occur in test.csv are scored: 27, 28, 709, 710 and 731–734. The train-only extras (71–74, 735/736) stay in the history. Reason: the metric is computed on test trains, and in train the extras have different occupancy behaviour.

### Folds
| Fold | Cutoff | Window | What it represents | Main limitation |
|---|---|---|---|---|
| F1 | 2025-03-01 | Mar–Jun 2025 | seasonal analog of test: Novruz, Ramazan and Qurban bayramı blocks, same horizon | only about 8.5 months of daily-service history. 709/710 enter the reduced-trainset regime in April. The 731–734 extension is unseen (Jun 15) |
| F3 | 2025-07-01 | Jul–Oct 2025 | post-extension 731–734, summer and autumn | **no ≥3-day holiday blocks at all**. 709/710 are in the reduced regime the whole time. Only 2 weeks of 13-segment history |
| F2 | 2025-11-01 | Nov 2025–Feb 2026 | most recent regime, closest in time to test | Gəncə–Qəbələ (27/28) **cold-starts** inside the window, which the real test never does |
| F4 | 2026-02-01 | Feb 2026 (diagnostic) | 27/28 with about 3 weeks of history | 1 month and about 56 trips of 27/28, so it is noisy and has no late horizon |

Each fold is scored as: `all`; `early` (< 46 days after the cutoff, public-like) and `late` (private-like); `warm` (trains with history before the cutoff); and `core` (731–734 only).

### Selection score
`mean3_warm` = the unweighted mean of warm-start WRMSE over F1, F3 and F2. The v1 weights of 0.6/0.4 were arbitrary and are dropped. Equal weights state no preference among imperfect analogs. Warm-start removes the F2 cold-start artefact, which doesn't occur in test. Always read F1-late, `core` and F4 alongside it. This is a working choice, not an optimality claim.

### Promotion rule
A challenger replaces the champion only if:
1. `mean3_warm` improves, and the paired trip-level bootstrap 95% CI of the per-fold difference lies below 0 on at least 2 of the 3 folds, with none clearly above 0;
2. the leakage and row-independence tests pass;
3. a clean rerun reproduces the scores. Baselines reproduce exactly.

Differences smaller than about 0.002 in `mean3_warm` are inside fold noise. Don't treat them as wins. The organizers' 0.002 reproducibility tolerance is **not** a promotion threshold.

### Known blind spots
- **709/710**, about 9% of test trip weight: no fold reflects the post-Nov-2025 regime with full-size trainsets except partly F2 and F4.
- **27/28**, about 30% of test trip weight: validated only by F4 (1 month).
- Holiday effects are validated mainly by F1 (one spring), so estimates are noisy.

## v1 (2026-11-15). Superseded
F1 and F2 only, weighted 0.6/0.4, with the extras included in scoring. Superseded before any model was promoted.
