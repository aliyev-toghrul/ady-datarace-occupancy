# Phase 3, H13: direction-preserving weekday/weekend pooling

## 1. Pre-registration (written and committed before any H13 score was computed)

### What B3 and H12 do (from the code)
- **Trip ratio.** For each history trip, `r = trip mean occupancy / (that train's mean over the same calendar month)` (`baselines._trip_table`). History means rows with `trip_date < cutoff` (`validation.split`). The day-of-week factors are computed only from those rows.
- **B3.** `f(i,d) = (Σ_{trips of i on weekday d} r + mf) / (n_id + mf)`, with mf = 5. The factor is shrunk toward 1.
- **H12.** Same, but shrunk toward a route factor `f(route,d)`. That route factor pools the route's daily-service trains on weekday d, and is itself shrunk toward 1.
  - For 27/28 this averages 27's Saturday peak with 28's Sunday peak (F-26).

### H13 factorization
Weekday class `k(d)`: **weekday** = Mon–Fri (d = 0..4), **weekend** = Sat–Sun (d = 5, 6). Azerbaijan has a five-day work week, so this split comes from the calendar, not from the data.

```
f13(i,d) = C(i,k(d)) × S(i,d)

contrast (pooled):   C(route,k) = (Σ_{daily trains j on route} Σ_{trips of j in class k} r + mf) / (n_route,k + mf)
                     C(i,k)     = (Σ_{trips of i in k} r + mf · C(route,k)) / (n_ik + mf)
split (own only):    q          = r / rbar(i,k)          rbar(i,k) = unshrunk mean of r over train i's trips in class k
                     S(i,d)     = (Σ_{trips of i on d} q + mf) / (n_id + mf)       (shrunk toward 1, no pooling)
```

- **Shared:** only `C`, the level of each weekday class relative to the train's monthly mean. This is the weekday-vs-weekend contrast.
- **Train-specific:** `S`, how a train's weekday-class level is split across the days inside that class. This keeps 27's Saturday peak and 28's Sunday peak, and each train's own weekday shape. It is regularised toward 1 (an even split) exactly as B3 regularises its factor.

### Pooling population, eligibility and strength (all reused, none chosen for H13)
- **Eligibility.** Same daily-service rule as H12 (`dow_pool.daily_trains`, DAILY_BALANCE = 0.5). It is computed from pre-cutoff history.
- **Non-daily trains** (709/710, 71–74, 735/736): B3's factor exactly. They are neither pooled nor changed.
- **Pooling population.** Daily-service trains on the same `route`, in pre-cutoff history. For Gəncə–Qəbələ that is 27 + 28.
- **Strength.** mf = 5 for every shrinkage (B3's value). No new tuned parameter, no grid.
- **Everything else frozen:** level (B3 or B5_route_m10_r50), holiday factor, segment profile, half-life 56. The holiday factor is re-estimated on `r / f`, exactly as B3 does with its own factor.

### Comparisons, metrics and decision rule (fixed now)
- **Configurations:**
  1. B3_h56 (reference)
  2. B3_h56 + H13
  3. B5_route_m10_r50 (diagnostic reference)
  4. B5_route_m10_r50 + H13 (interaction diagnostic)
  - B3_h56 + H12 is re-run as context only. It is not a candidate.
- **Bootstrap.** Paired trip-level bootstrap with CI(candidate − matching base): 2000 resamples, seed 0, negative = better.
  - Matching bases: B3+H13 vs B3; B5r50+H13 vs B5r50. Both are also reported against B3_h56, the champion, because promotion is relative to the champion.
- **Multiplicity.** The two H13 candidates use Bonferroni over 2 comparisons (97.5% CI) on the primary targets (F4, F4 27/28, pooled CS-QZ). Per-fold guardrails use 95% CIs (stricter for detecting harm).
- **Primary:** F4 (overall, 27, 28, 27+28) and CS-QZ (3 scenarios plus pooled).
- **Guardrails:** CS-QB, F1, F2 warm, F3, core 731–734 on every fold, and CSR.
- **Promotion (protocol v2/v3, unchanged):**
  1. mean3_warm improves, with the CI below 0 on ≥ 2 of F1/F3/F2 and none clearly above 0;
  2. the cold-start gate holds (not significantly worse on F4 or on most CS-QZ);
  3. no significant guardrail damage;
  4. tests pass and a rerun is identical.
- **Expected mechanism if H13 is right:** relative to H12, the Saturday bias on 27/28 falls (the H12 Saturday overshoot disappears), weekday bias stays about the H12 value, and core/CS-QZ move less than under H12, because their small per-train shape is kept.
- **Expected cost:** ~30 s, < 200 MB.

## 2. Results

`scripts/run_phase3_h13.py` at git `91e53ad`, 2026-11-16 10:36. Wall 48 s, peak RSS 163 MB, 4 CPUs (single-threaded numpy/pandas). Deterministic rerun identical: {'B3_h56+H13': True, 'B5_route_m10_r50+H13': True}.
F4 forecast horizon: 0–27 days after the 2026-02-01 cutoff (27/28 have 3 weeks of history). CS-QZ and CS-QB horizons: 0–121 days.
Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI entirely < 0, ✗ = entirely > 0.

### Scores (official WRMSE)

|                      |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_27 |   F4_28 |   F4_27+28 |   F4_GQ_bias |   CSR_all |   CSQZ_pool |   CSQB_pool |   CS_pool |
|:---------------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|--------:|-----------:|-------------:|----------:|------------:|------------:|----------:|
| B3_h56               |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1042 |   0.1603 |  0.2324 |  0.2781 |     0.2563 |       0.1342 |    0.0807 |      0.0781 |      0.2619 |    0.1083 |
| B3_h56+H13           |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1042 |   0.1689 |  0.2802 |  0.2657 |     0.273  |       0.1657 |    0.0805 |      0.0782 |      0.2619 |    0.1083 |
| B5_route_m10_r50     |   0.1239 |   0.0892 |   0.1941 |    0.0998 |       0.1043 |   0.1531 |  0.2128 |  0.2664 |     0.2411 |       0.093  |    0.0806 |      0.0775 |      0.2693 |    0.1096 |
| B5_route_m10_r50+H13 |   0.1238 |   0.0892 |   0.1941 |    0.0997 |       0.1043 |   0.153  |  0.2401 |  0.2421 |     0.2411 |       0.1212 |    0.0805 |      0.0777 |      0.2693 |    0.1096 |
| B3_h56+H12           |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1043 |   0.1571 |  0.2372 |  0.2621 |     0.2499 |       0.1433 |    0.0806 |      0.0789 |      0.2619 |    0.1086 |

### Guardrails: core 731–734, 709/710, horizon

|                      |   F1_core |   F3_core |   F2_core |   F4_core |   F1_709 |   F3_709 |   F2_709 |   F4_709 |   F1_early |   F1_late |   F3_early |   F3_late |   F2_early |   F2_late |
|:---------------------|----------:|----------:|----------:|----------:|---------:|---------:|---------:|---------:|-----------:|----------:|-----------:|----------:|-----------:|----------:|
| B3_h56               |    0.0914 |    0.0708 |    0.0626 |    0.0598 |   0.2452 |   0.1819 |   0.2561 |   0.2364 |     0.1404 |    0.1121 |     0.0898 |    0.0914 |     0.0871 |    0.2277 |
| B3_h56+H13           |    0.0914 |    0.0708 |    0.0625 |    0.0597 |   0.2452 |   0.1819 |   0.2561 |   0.2364 |     0.1403 |    0.1121 |     0.09   |    0.0913 |     0.0871 |    0.2278 |
| B5_route_m10_r50     |    0.0914 |    0.0704 |    0.0628 |    0.0601 |   0.2454 |   0.1762 |   0.2625 |   0.2405 |     0.1405 |    0.1121 |     0.0896 |    0.0889 |     0.0862 |    0.2288 |
| B5_route_m10_r50+H13 |    0.0914 |    0.0704 |    0.0627 |    0.06   |   0.2454 |   0.1762 |   0.2625 |   0.2405 |     0.1404 |    0.1122 |     0.0898 |    0.0889 |     0.0862 |    0.2288 |
| B3_h56+H12           |    0.0914 |    0.0708 |    0.0626 |    0.0597 |   0.2452 |   0.1819 |   0.2561 |   0.2364 |     0.1403 |    0.1122 |     0.0902 |    0.0912 |     0.087  |    0.2277 |

### Cold-start scenarios

|                      |   CS-QZ-25-03_all |   CS-QZ-25-07_all |   CS-QZ-25-11_all |   CS-QB-25-03_all |   CS-QB-25-07_all |   CS-QB-25-11_all |
|:---------------------|------------------:|------------------:|------------------:|------------------:|------------------:|------------------:|
| B3_h56               |            0.0898 |            0.069  |            0.0739 |            0.2908 |            0.2004 |            0.2846 |
| B3_h56+H13           |            0.0898 |            0.0687 |            0.0746 |            0.2908 |            0.2004 |            0.2846 |
| B5_route_m10_r50     |            0.0899 |            0.0684 |            0.0725 |            0.3029 |            0.1883 |            0.3017 |
| B5_route_m10_r50+H13 |            0.0899 |            0.0682 |            0.0732 |            0.3029 |            0.1883 |            0.3017 |
| B3_h56+H12           |            0.0904 |            0.0686 |            0.0761 |            0.2908 |            0.2004 |            0.2846 |

### Paired trip bootstrap vs the matching base (95%, 2000 resamples)

|                                         | F1               | F3               | F2               | F4               | CSR                | CS-QZ-25-03      | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F4_27            | F4_28            | F4_27+28         | F1_core          | F3_core          | F2_core          | F4_core          | better/worse   |
|:----------------------------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-------------------|:-----------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:---------------|
| B3_h56+H13 − B3_h56                     | -0.0001..+0.0000 | -0.0000..+0.0001 | -0.0000..+0.0000 | -0.0207..+0.0361 | -0.0003..-0.0000 ✓ | -0.0005..+0.0004 | -0.0005..+0.0000   | -0.0003..+0.0015   | +0.0000..+0.0000 ✗ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0469..+0.1198 | -0.0816..+0.0564 | -0.0396..+0.0715 | -0.0001..+0.0001 | -0.0001..+0.0001 | -0.0002..+0.0000 | -0.0002..+0.0000 | 3/1            |
| B5_route_m10_r50+H13 − B5_route_m10_r50 | -0.0001..+0.0000 | -0.0000..+0.0001 | -0.0000..+0.0000 | -0.0250..+0.0255 | -0.0003..-0.0000 ✓ | -0.0005..+0.0004 | -0.0005..+0.0000   | -0.0002..+0.0016   | +0.0000..+0.0000 ✗ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0565..+0.0973 | -0.0804..+0.0409 | -0.0491..+0.0519 | -0.0001..+0.0001 | -0.0001..+0.0001 | -0.0002..+0.0000 | -0.0002..+0.0000 | 3/1            |
| B3_h56+H12 − B3_h56                     | -0.0001..+0.0001 | -0.0000..+0.0001 | -0.0000..+0.0000 | -0.0184..+0.0121 | -0.0002..+0.0001   | -0.0000..+0.0012 | -0.0006..-0.0001 ✓ | +0.0006..+0.0036 ✗ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0403..+0.0438 | -0.0554..+0.0279 | -0.0358..+0.0238 | -0.0001..+0.0002 | -0.0001..+0.0002 | -0.0002..+0.0001 | -0.0002..+0.0001 | 4/1            |

### Paired trip bootstrap of the interaction candidate vs the champion B3_h56 (95%)

|                               | F1               | F3                 | F2                 | F4               | CSR                | CS-QZ-25-03      | CS-QZ-25-07        | CS-QZ-25-11      | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F4_27            | F4_28            | F4_27+28         | F1_core          | F3_core            | F2_core          | F4_core          | better/worse   |
|:------------------------------|:-----------------|:-------------------|:-------------------|:-----------------|:-------------------|:-----------------|:-------------------|:-----------------|:-------------------|:-------------------|:-------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-------------------|:-----------------|:-----------------|:---------------|
| B5_route_m10_r50+H13 − B3_h56 | -0.0001..+0.0001 | -0.0024..-0.0007 ✓ | +0.0001..+0.0013 ✗ | -0.0271..+0.0127 | -0.0003..-0.0000 ✓ | -0.0004..+0.0005 | -0.0011..-0.0004 ✓ | -0.0016..+0.0001 | +0.0107..+0.0133 ✗ | -0.0154..-0.0083 ✓ | +0.0088..+0.0245 ✗ | -0.0645..+0.0642 | -0.0796..+0.0105 | -0.0545..+0.0249 | -0.0001..+0.0001 | -0.0005..-0.0003 ✓ | -0.0000..+0.0002 | -0.0002..+0.0006 | 5/3            |

### Primary targets, Bonferroni-adjusted over 2 H13 candidates (97.5% CI)

|                                         | F4               | CSQZ_pool          | F4_27            | F4_28            | F4_27+28         |
|:----------------------------------------|:-----------------|:-------------------|:-----------------|:-----------------|:-----------------|
| B3_h56+H13 − B3_h56                     | -0.0229..+0.0402 | -0.0003..+0.0005   | -0.0580..+0.1306 | -0.0912..+0.0677 | -0.0499..+0.0769 |
| B5_route_m10_r50+H13 − B3_h56           | -0.0286..+0.0156 | -0.0008..-0.0001 ✓ | -0.0725..+0.0706 | -0.0834..+0.0173 | -0.0618..+0.0286 |
| B5_route_m10_r50+H13 − B5_route_m10_r50 | -0.0282..+0.0289 | -0.0003..+0.0005   | -0.0683..+0.1082 | -0.0874..+0.0508 | -0.0566..+0.0591 |

### F4, trains 27 / 28 / pooled, by day type

mse = bias² + var_resid, and mse = trip_level_mse + within_trip_mse. All weighted by 1/n_segments.

| model                | trains   | days    |   trips |   wrmse |   actual |   pred |    bias |    mse |   bias2 |   var_resid |   trip_level_mse |   within_trip_mse |
|:---------------------|:---------|:--------|--------:|--------:|---------:|-------:|--------:|-------:|--------:|------------:|-----------------:|------------------:|
| B3_h56               | 27       | all     |      28 |  0.2324 |   0.1624 | 0.3039 |  0.1415 | 0.054  |  0.02   |      0.034  |           0.0538 |            0.0002 |
| B3_h56               | 27       | weekday |      20 |  0.1773 |   0.074  | 0.2426 |  0.1686 | 0.0314 |  0.0284 |      0.003  |           0.0313 |            0.0002 |
| B3_h56               | 27       | Sat     |       4 |  0.3554 |   0.3976 | 0.5241 |  0.1266 | 0.1263 |  0.016  |      0.1103 |           0.1259 |            0.0004 |
| B3_h56               | 27       | Sun     |       4 |  0.3073 |   0.3691 | 0.3902 |  0.0211 | 0.0945 |  0.0004 |      0.094  |           0.0943 |            0.0002 |
| B3_h56               | 28       | all     |      28 |  0.2781 |   0.1827 | 0.3095 |  0.1268 | 0.0773 |  0.0161 |      0.0613 |           0.077  |            0.0004 |
| B3_h56               | 28       | weekday |      20 |  0.2055 |   0.0637 | 0.2643 |  0.2005 | 0.0422 |  0.0402 |      0.002  |           0.042  |            0.0002 |
| B3_h56               | 28       | Sat     |       4 |  0.3661 |   0.302  | 0.4009 |  0.0989 | 0.1341 |  0.0098 |      0.1243 |           0.1329 |            0.0012 |
| B3_h56               | 28       | Sun     |       4 |  0.4431 |   0.6581 | 0.4443 | -0.2138 | 0.1963 |  0.0457 |      0.1506 |           0.1959 |            0.0004 |
| B3_h56               | 27+28    | all     |      56 |  0.2563 |   0.1725 | 0.3067 |  0.1342 | 0.0657 |  0.018  |      0.0477 |           0.0654 |            0.0003 |
| B3_h56               | 27+28    | weekday |      40 |  0.1919 |   0.0689 | 0.2535 |  0.1846 | 0.0368 |  0.0341 |      0.0028 |           0.0366 |            0.0002 |
| B3_h56               | 27+28    | Sat     |       8 |  0.3608 |   0.3498 | 0.4625 |  0.1127 | 0.1302 |  0.0127 |      0.1175 |           0.1294 |            0.0008 |
| B3_h56               | 27+28    | Sun     |       8 |  0.3813 |   0.5136 | 0.4172 | -0.0964 | 0.1454 |  0.0093 |      0.1361 |           0.1451 |            0.0003 |
| B3_h56+H13           | 27       | all     |      28 |  0.2802 |   0.1624 | 0.3393 |  0.177  | 0.0785 |  0.0313 |      0.0472 |           0.0782 |            0.0003 |
| B3_h56+H13           | 27       | weekday |      20 |  0.113  |   0.074  | 0.1725 |  0.0985 | 0.0128 |  0.0097 |      0.0031 |           0.0126 |            0.0002 |
| B3_h56+H13           | 27       | Sat     |       4 |  0.5231 |   0.3976 | 0.8009 |  0.4033 | 0.2736 |  0.1627 |      0.111  |           0.2726 |            0.0011 |
| B3_h56+H13           | 27       | Sun     |       4 |  0.4604 |   0.3691 | 0.712  |  0.3429 | 0.212  |  0.1176 |      0.0944 |           0.2115 |            0.0005 |
| B3_h56+H13           | 28       | all     |      28 |  0.2657 |   0.1827 | 0.3371 |  0.1544 | 0.0706 |  0.0238 |      0.0468 |           0.0702 |            0.0005 |
| B3_h56+H13           | 28       | weekday |      20 |  0.1494 |   0.0637 | 0.2062 |  0.1425 | 0.0223 |  0.0203 |      0.002  |           0.0221 |            0.0002 |
| B3_h56+H13           | 28       | Sat     |       4 |  0.4792 |   0.302  | 0.6268 |  0.3247 | 0.2296 |  0.1054 |      0.1242 |           0.2285 |            0.0011 |
| B3_h56+H13           | 28       | Sun     |       4 |  0.3913 |   0.6581 | 0.7021 |  0.044  | 0.1531 |  0.0019 |      0.1511 |           0.1521 |            0.001  |
| B3_h56+H13           | 27+28    | all     |      56 |  0.273  |   0.1725 | 0.3382 |  0.1657 | 0.0746 |  0.0275 |      0.0471 |           0.0742 |            0.0004 |
| B3_h56+H13           | 27+28    | weekday |      40 |  0.1325 |   0.0689 | 0.1893 |  0.1205 | 0.0175 |  0.0145 |      0.003  |           0.0174 |            0.0002 |
| B3_h56+H13           | 27+28    | Sat     |       8 |  0.5016 |   0.3498 | 0.7138 |  0.364  | 0.2516 |  0.1325 |      0.1191 |           0.2506 |            0.0011 |
| B3_h56+H13           | 27+28    | Sun     |       8 |  0.4272 |   0.5136 | 0.7071 |  0.1934 | 0.1825 |  0.0374 |      0.1451 |           0.1818 |            0.0007 |
| B5_route_m10_r50     | 27       | all     |      28 |  0.2128 |   0.1624 | 0.2642 |  0.1019 | 0.0453 |  0.0104 |      0.0349 |           0.0451 |            0.0002 |
| B5_route_m10_r50     | 27       | weekday |      20 |  0.1474 |   0.074  | 0.2109 |  0.137  | 0.0217 |  0.0188 |      0.003  |           0.0216 |            0.0002 |
| B5_route_m10_r50     | 27       | Sat     |       4 |  0.337  |   0.3976 | 0.4557 |  0.0582 | 0.1136 |  0.0034 |      0.1102 |           0.1133 |            0.0003 |
| B5_route_m10_r50     | 27       | Sun     |       4 |  0.308  |   0.3691 | 0.3392 | -0.0299 | 0.0949 |  0.0009 |      0.094  |           0.0947 |            0.0001 |
| B5_route_m10_r50     | 28       | all     |      28 |  0.2664 |   0.1827 | 0.2668 |  0.0841 | 0.0709 |  0.0071 |      0.0639 |           0.0706 |            0.0004 |
| B5_route_m10_r50     | 28       | weekday |      20 |  0.1698 |   0.0637 | 0.2278 |  0.1641 | 0.0288 |  0.0269 |      0.0019 |           0.0286 |            0.0002 |
| B5_route_m10_r50     | 28       | Sat     |       4 |  0.3553 |   0.302  | 0.3456 |  0.0436 | 0.1262 |  0.0019 |      0.1243 |           0.125  |            0.0012 |
| B5_route_m10_r50     | 28       | Sun     |       4 |  0.4756 |   0.6581 | 0.383  | -0.2752 | 0.2262 |  0.0757 |      0.1505 |           0.2259 |            0.0003 |
| B5_route_m10_r50     | 27+28    | all     |      56 |  0.2411 |   0.1725 | 0.2655 |  0.093  | 0.0581 |  0.0086 |      0.0495 |           0.0578 |            0.0003 |
| B5_route_m10_r50     | 27+28    | weekday |      40 |  0.159  |   0.0689 | 0.2194 |  0.1505 | 0.0253 |  0.0227 |      0.0026 |           0.0251 |            0.0002 |
| B5_route_m10_r50     | 27+28    | Sat     |       8 |  0.3463 |   0.3498 | 0.4007 |  0.0509 | 0.1199 |  0.0026 |      0.1173 |           0.1191 |            0.0008 |
| B5_route_m10_r50     | 27+28    | Sun     |       8 |  0.4007 |   0.5136 | 0.3611 | -0.1525 | 0.1605 |  0.0233 |      0.1373 |           0.1603 |            0.0002 |
| B5_route_m10_r50+H13 | 27       | all     |      28 |  0.2401 |   0.1624 | 0.296  |  0.1337 | 0.0576 |  0.0179 |      0.0398 |           0.0574 |            0.0003 |
| B5_route_m10_r50+H13 | 27       | weekday |      20 |  0.0942 |   0.074  | 0.1505 |  0.0765 | 0.0089 |  0.0059 |      0.003  |           0.0087 |            0.0002 |
| B5_route_m10_r50+H13 | 27       | Sat     |       4 |  0.4487 |   0.3976 | 0.6987 |  0.3011 | 0.2014 |  0.0907 |      0.1107 |           0.2006 |            0.0008 |
| B5_route_m10_r50+H13 | 27       | Sun     |       4 |  0.3972 |   0.3691 | 0.6212 |  0.2521 | 0.1578 |  0.0635 |      0.0942 |           0.1574 |            0.0004 |
| B5_route_m10_r50+H13 | 28       | all     |      28 |  0.2421 |   0.1827 | 0.2914 |  0.1087 | 0.0586 |  0.0118 |      0.0468 |           0.0582 |            0.0004 |
| B5_route_m10_r50+H13 | 28       | weekday |      20 |  0.1227 |   0.0637 | 0.1782 |  0.1145 | 0.015  |  0.0131 |      0.0019 |           0.0148 |            0.0002 |
| B5_route_m10_r50+H13 | 28       | Sat     |       4 |  0.4262 |   0.302  | 0.5417 |  0.2397 | 0.1816 |  0.0574 |      0.1242 |           0.1805 |            0.0011 |
| B5_route_m10_r50+H13 | 28       | Sun     |       4 |  0.3918 |   0.6581 | 0.6068 | -0.0513 | 0.1535 |  0.0026 |      0.1509 |           0.1528 |            0.0007 |
| B5_route_m10_r50+H13 | 27+28    | all     |      56 |  0.2411 |   0.1725 | 0.2937 |  0.1212 | 0.0581 |  0.0147 |      0.0435 |           0.0578 |            0.0004 |
| B5_route_m10_r50+H13 | 27+28    | weekday |      40 |  0.1094 |   0.0689 | 0.1643 |  0.0955 | 0.012  |  0.0091 |      0.0028 |           0.0118 |            0.0002 |
| B5_route_m10_r50+H13 | 27+28    | Sat     |       8 |  0.4376 |   0.3498 | 0.6202 |  0.2704 | 0.1915 |  0.0731 |      0.1184 |           0.1905 |            0.0009 |
| B5_route_m10_r50+H13 | 27+28    | Sun     |       8 |  0.3945 |   0.5136 | 0.614  |  0.1004 | 0.1557 |  0.0101 |      0.1456 |           0.1551 |            0.0006 |
| B3_h56+H12           | 27       | all     |      28 |  0.2372 |   0.1624 | 0.3111 |  0.1487 | 0.0563 |  0.0221 |      0.0342 |           0.056  |            0.0003 |
| B3_h56+H12           | 27       | weekday |      20 |  0.1356 |   0.074  | 0.1977 |  0.1237 | 0.0184 |  0.0153 |      0.0031 |           0.0182 |            0.0002 |
| B3_h56+H12           | 27       | Sat     |       4 |  0.4309 |   0.3976 | 0.6715 |  0.274  | 0.1857 |  0.0751 |      0.1106 |           0.185  |            0.0007 |
| B3_h56+H12           | 27       | Sun     |       4 |  0.3408 |   0.3691 | 0.5176 |  0.1485 | 0.1162 |  0.022  |      0.0941 |           0.1159 |            0.0003 |
| B3_h56+H12           | 28       | all     |      28 |  0.2621 |   0.1827 | 0.3206 |  0.1379 | 0.0687 |  0.019  |      0.0497 |           0.0683 |            0.0004 |
| B3_h56+H12           | 28       | weekday |      20 |  0.1644 |   0.0637 | 0.2214 |  0.1576 | 0.027  |  0.0248 |      0.0022 |           0.0268 |            0.0002 |
| B3_h56+H12           | 28       | Sat     |       4 |  0.4345 |   0.302  | 0.5563 |  0.2542 | 0.1888 |  0.0646 |      0.1242 |           0.1877 |            0.0011 |
| B3_h56+H12           | 28       | Sun     |       4 |  0.396  |   0.6581 | 0.5808 | -0.0773 | 0.1568 |  0.006  |      0.1508 |           0.1562 |            0.0007 |
| B3_h56+H12           | 27+28    | all     |      56 |  0.2499 |   0.1725 | 0.3158 |  0.1433 | 0.0625 |  0.0205 |      0.0419 |           0.0621 |            0.0003 |
| B3_h56+H12           | 27+28    | weekday |      40 |  0.1507 |   0.0689 | 0.2095 |  0.1406 | 0.0227 |  0.0198 |      0.0029 |           0.0225 |            0.0002 |
| B3_h56+H12           | 27+28    | Sat     |       8 |  0.4327 |   0.3498 | 0.6139 |  0.2641 | 0.1873 |  0.0698 |      0.1175 |           0.1863 |            0.0009 |
| B3_h56+H12           | 27+28    | Sun     |       8 |  0.3694 |   0.5136 | 0.5492 |  0.0356 | 0.1365 |  0.0013 |      0.1352 |           0.136  |            0.0005 |

### Day-of-week factors at the F4 cutoff: counts, shrink weights, B3 vs H12 vs H13

n_id = trips on that weekday, n_ik = trips in that class. w_C_prior = weight on the route contrast. w_S_prior = weight on an even split.

|   train |   dow |   n_id |   n_ik |   raw r |   B3 f |   H12 f |   C_route |     C |   w_C_prior |     S |   w_S_prior |   H13 f |
|--------:|------:|-------:|-------:|--------:|-------:|--------:|----------:|------:|------------:|------:|------------:|--------:|
|      27 |     0 |      3 |     15 |   0.314 |  0.743 |   0.551 |     0.615 | 0.509 |        0.25 | 0.874 |       0.625 |   0.445 |
|      27 |     1 |      3 |     15 |   0.721 |  0.895 |   0.772 |     0.615 | 0.509 |        0.25 | 1.196 |       0.625 |   0.608 |
|      27 |     2 |      3 |     15 |   0.442 |  0.791 |   0.672 |     0.615 | 0.509 |        0.25 | 0.975 |       0.625 |   0.496 |
|      27 |     3 |      3 |     15 |   0.397 |  0.774 |   0.615 |     0.615 | 0.509 |        0.25 | 0.94  |       0.625 |   0.478 |
|      27 |     4 |      3 |     15 |   0.492 |  0.809 |   0.636 |     0.615 | 0.509 |        0.25 | 1.015 |       0.625 |   0.516 |
|      27 |     5 |      3 |      5 |   2.956 |  1.734 |   2.206 |     1.898 | 2.239 |        0.5  | 1.055 |       0.625 |   2.362 |
|      27 |     6 |      2 |      5 |   2.017 |  1.291 |   1.7   |     1.898 | 2.239 |        0.5  | 0.938 |       0.714 |   2.1   |
|      28 |     0 |      3 |     15 |   0.563 |  0.836 |   0.645 |     0.615 | 0.625 |        0.25 | 0.961 |       0.625 |   0.601 |
|      28 |     1 |      3 |     15 |   0.555 |  0.833 |   0.71  |     0.615 | 0.625 |        0.25 | 0.956 |       0.625 |   0.598 |
|      28 |     2 |      3 |     15 |   0.86  |  0.947 |   0.828 |     0.615 | 0.625 |        0.25 | 1.138 |       0.625 |   0.711 |
|      28 |     3 |      3 |     15 |   0.671 |  0.877 |   0.718 |     0.615 | 0.625 |        0.25 | 1.026 |       0.625 |   0.641 |
|      28 |     4 |      3 |     15 |   0.493 |  0.81  |   0.637 |     0.615 | 0.625 |        0.25 | 0.919 |       0.625 |   0.575 |
|      28 |     5 |      3 |      5 |   1.815 |  1.306 |   1.778 |     1.898 | 2.007 |        0.5  | 0.947 |       0.625 |   1.9   |
|      28 |     6 |      2 |      5 |   2.564 |  1.447 |   1.856 |     1.898 | 2.007 |        0.5  | 1.061 |       0.714 |   2.128 |

### Weekend split before and after (ratios of factors; raw r = unshrunk history mean)

|                    |    27 |    28 |
|:-------------------|------:|------:|
| raw r: Sat/weekday | 6.248 | 2.888 |
| raw r: Sun/weekday | 4.262 | 4.08  |
| raw r: Sat/Sun     | 1.466 | 0.708 |
| B3 f: Sat/weekday  | 2.16  | 1.517 |
| B3 f: Sun/weekday  | 1.608 | 1.681 |
| B3 f: Sat/Sun      | 1.343 | 0.902 |
| H12 f: Sat/weekday | 3.397 | 2.513 |
| H12 f: Sun/weekday | 2.618 | 2.624 |
| H12 f: Sat/Sun     | 1.298 | 0.958 |
| H13 f: Sat/weekday | 4.643 | 3.039 |
| H13 f: Sun/weekday | 4.128 | 3.405 |
| H13 f: Sat/Sun     | 1.125 | 0.893 |

## 3. Decision: **REJECT. B3_h56 stays champion.**

### Against the pre-registered rule
- **mean3_warm.** 0.1042 for B3 + H13, identical to B3. 0.1043 for B5_r50 + H13. No main fold has CI < 0, so promotion criterion 1 fails.
- **F4, 27+28.**
  - B3 + H13: 0.273 vs 0.256 for B3 (worse at the point estimate). CI −0.040 … +0.072 (97.5%: −0.050 … +0.077).
  - B5_r50 + H13: 0.2411 vs 0.2411 for B5_r50 (no change).
- **CS-QZ (primary).** No significant change. Pooled CS-QZ 0.0782 vs 0.0781. Unlike H12, H13 does not hurt CS-QZ-25-11, because each Qazax train keeps its own shape.
- **Guardrails.** F1, F3, F2-warm and core 731–734 are within ±0.0002 on every fold. 709/710 and CS-QB move by < 0.00005: the factors are bit-identical, and only the network-mean level prior shifts slightly. CSR is marginally better.
- **Pre-registered mechanism (falsified).** Prediction: Saturday bias on 27/28 below H12's +0.26, weekday bias about H12's. Observed:

| 27+28, F4 bias | B3 | H12 | H13 |
|---|---|---|---|
| Weekday | +0.18 | +0.14 | **+0.12** |
| Saturday | +0.11 | +0.26 | **+0.36** |
| Sunday | −0.10 | +0.04 | **+0.19** |

### Why it failed (diagnostics, aggregate only)
1. **The contrast is now right, but the multiplicative model amplifies the level bias.**
   - The Saturday/weekday factor ratio for 27 goes from 2.2 (B3) to 4.6 (H13); history shows 6.2. Weekday error falls by half: MSE 0.037 → 0.018.
   - The 27/28 level is still too high: B3 shrinks it toward the network mean (F-20), and F4 occupancy fell below January's.
   - A larger weekend multiplier on an inflated level overshoots the weekend: predicted Sat 0.71 and Sun 0.71, against actual 0.35 and 0.51.
   - The mean prediction also rises (0.307 → 0.338). The level is a ratio estimator (mean of trip mean ÷ factor), so it shifts when the factors change.
2. **The own Sat/Sun split is not actually preserved at this sample size.**
   - S(i,d) uses 2–3 trips per day against mf = 5, so 62–71% of the weight goes to an even split.
   - 27's Sat/Sun ratio is 1.47 raw, 1.34 under B3, 1.30 under H12 and **1.13 under H13**. 28's is 0.71 raw and 0.89 under H13.
   - The factorization keeps the split in principle. B3's shrinkage strength erases most of it in practice.
3. **27/28 weekend error is mostly variance.** On weekends, var_resid is 0.12–0.15 of a 0.18–0.25 MSE. Each train has only 4 Saturdays and 4 Sundays in F4, and their spread is large (28: Sundays average 0.66, Saturdays 0.30). No day-of-week factor estimated from 3 weeks can be validated on this sample. The CIs on 27 and 28 separately span ±0.05–0.13.

### Risks and limits
- F4 is 56 trips of 27/28 with a 0–27 day horizon. The test horizon is 0–121 days, during the Novruz/Ramazan block.
- Of all the H-series results, only the weekday improvement is consistent (H12 and H13 both reduce weekday bias). It is not separable from the level question (F-21).
- Strength mf = 5 was reused, not tuned. Tuning it now on F4 would be post-hoc and is not recommended.

## 4. Reproduce

```
cd ~/Projects/ady-datarace && uv run pytest -q -k h13     # 9 focused H13 tests
uv run pytest -q                                          # full suite: 53 tests
uv run python scripts/run_phase3_h13.py                   # ~50 s, ~165 MB; appends section 2 here + 2 ledger rows
```
The pre-registration (section 1) and the code were committed in `9950d83`, and the runner in its own commit, before the first H13 score. That makes the order checkable.
