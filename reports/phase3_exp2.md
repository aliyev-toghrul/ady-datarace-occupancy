# Phase 3, experiment 2: route-pooled day-of-week factor (H12)

`scripts/run_phase3_exp2.py` at git `83b38e0`, 2026-11-16 09:59. Peak RSS 173 MB. Deterministic rerun identical: **True**. Daily-service rule: DAILY_BALANCE = 0.5 (fixed before the run).
Four pre-specified configurations, no parameter search. ✓ = CI of WRMSE(challenger) − WRMSE(B3_h56) entirely below 0, ✗ entirely above 0.

## Scores (official WRMSE)

|                      |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_GQ |   F4_GQ_bias |   CSR_all |   CSQZ_pool |   CSQB_pool |   CS_pool |   runtime_s |
|:---------------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|-------------:|----------:|------------:|------------:|----------:|------------:|
| B3_h56               |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1042 |   0.1603 |  0.2563 |       0.1342 |    0.0807 |      0.0781 |      0.2619 |    0.1083 |      0.7002 |
| B3_h56+H12           |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1043 |   0.1571 |  0.2499 |       0.1433 |    0.0806 |      0.0789 |      0.2619 |    0.1086 |      2.4245 |
| B5_route_m10_r50     |   0.1239 |   0.0892 |   0.1941 |    0.0998 |       0.1043 |   0.1531 |  0.2411 |       0.093  |    0.0806 |      0.0775 |      0.2693 |    0.1096 |      1.1889 |
| B5_route_m10_r50+H12 |   0.1239 |   0.0892 |   0.1941 |    0.0998 |       0.1043 |   0.1467 |  0.2285 |       0.1008 |    0.0806 |      0.0783 |      0.2693 |    0.1099 |      3.0507 |

## Guardrails: core 731–734, 709/710, horizon

|                      |   F1_core |   F3_core |   F2_core |   F4_core |   F1_709 |   F3_709 |   F2_709 |   F4_709 |   F1_early |   F1_late |   F3_early |   F3_late |   F2_early |   F2_late |
|:---------------------|----------:|----------:|----------:|----------:|---------:|---------:|---------:|---------:|-----------:|----------:|-----------:|----------:|-----------:|----------:|
| B3_h56               |    0.0914 |    0.0708 |    0.0626 |    0.0598 |   0.2452 |   0.1819 |   0.2561 |   0.2364 |     0.1404 |    0.1121 |     0.0898 |    0.0914 |     0.0871 |    0.2277 |
| B3_h56+H12           |    0.0914 |    0.0708 |    0.0626 |    0.0597 |   0.2452 |   0.1819 |   0.2561 |   0.2364 |     0.1403 |    0.1122 |     0.0902 |    0.0912 |     0.087  |    0.2277 |
| B5_route_m10_r50     |    0.0914 |    0.0704 |    0.0628 |    0.0601 |   0.2454 |   0.1762 |   0.2625 |   0.2405 |     0.1405 |    0.1121 |     0.0896 |    0.0889 |     0.0862 |    0.2288 |
| B5_route_m10_r50+H12 |    0.0914 |    0.0704 |    0.0627 |    0.0601 |   0.2454 |   0.1762 |   0.2625 |   0.2405 |     0.1404 |    0.1122 |     0.09   |    0.0888 |     0.0862 |    0.2288 |

## Cold-start scenarios

|                      |   CS-QZ-25-03_all |   CS-QZ-25-07_all |   CS-QZ-25-11_all |   CS-QB-25-03_all |   CS-QB-25-07_all |   CS-QB-25-11_all |
|:---------------------|------------------:|------------------:|------------------:|------------------:|------------------:|------------------:|
| B3_h56               |            0.0898 |            0.069  |            0.0739 |            0.2908 |            0.2004 |            0.2846 |
| B3_h56+H12           |            0.0904 |            0.0686 |            0.0761 |            0.2908 |            0.2004 |            0.2846 |
| B5_route_m10_r50     |            0.0899 |            0.0684 |            0.0725 |            0.3029 |            0.1883 |            0.3017 |
| B5_route_m10_r50+H12 |            0.0905 |            0.0681 |            0.0748 |            0.3029 |            0.1883 |            0.3017 |

## Paired trip bootstrap vs B3_h56 (95%, 2000 resamples)

|                      | F1                 | F3                 | F2                 | F4                 | CSR                | CS-QZ-25-03        | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F4_GQ              | better/worse   |
|:---------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:---------------|
| B3_h56+H12           | -0.0001..+0.0001   | -0.0000..+0.0001   | -0.0000..+0.0000   | -0.0184..+0.0121   | -0.0002..+0.0001   | -0.0000..+0.0012   | -0.0006..-0.0001 ✓ | +0.0006..+0.0036 ✗ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0358..+0.0238   | 4/1            |
| B5_route_m10_r50     | +0.0000..+0.0001 ✗ | -0.0024..-0.0008 ✓ | +0.0001..+0.0013 ✗ | -0.0153..-0.0001 ✓ | -0.0000..-0.0000 ✓ | +0.0001..+0.0001 ✗ | -0.0010..-0.0001 ✓ | -0.0016..-0.0012 ✓ | +0.0107..+0.0133 ✗ | -0.0154..-0.0083 ✓ | +0.0088..+0.0245 ✗ | -0.0313..-0.0011 ✓ | 7/5            |
| B5_route_m10_r50+H12 | -0.0000..+0.0002   | -0.0024..-0.0007 ✓ | +0.0001..+0.0013 ✗ | -0.0219..-0.0052 ✓ | -0.0002..+0.0001   | +0.0000..+0.0013 ✗ | -0.0013..-0.0006 ✓ | -0.0006..+0.0023   | +0.0107..+0.0133 ✗ | -0.0154..-0.0083 ✓ | +0.0088..+0.0245 ✗ | -0.0445..-0.0117 ✓ | 5/4            |

## Multiplicity-adjusted CIs on the primary targets (Bonferroni over 3 challengers, 98.3%)

|                      | F4_GQ (98.3%)      | CSQZ_pool (98.3%)   | F4 (98.3%)         |
|:---------------------|:-------------------|:--------------------|:-------------------|
| B3_h56+H12           | -0.0416..+0.0306   | +0.0002..+0.0015 ✗  | -0.0212..+0.0149   |
| B5_route_m10_r50     | -0.0349..+0.0019   | -0.0007..-0.0004 ✓  | -0.0170..+0.0016   |
| B5_route_m10_r50+H12 | -0.0480..-0.0084 ✓ | -0.0004..+0.0009    | -0.0232..-0.0037 ✓ |

## Weekday / Saturday / Sunday: error, bias and occupancy (weighted by 1/n_segments)

| model                | scope        | days    |   trips |   wrmse |    bias |   actual |   pred |
|:---------------------|:-------------|:--------|--------:|--------:|--------:|---------:|-------:|
| B3_h56               | F4 27/28     | weekday |      40 |  0.1919 |  0.1846 |   0.0689 | 0.2535 |
| B3_h56               | F4 27/28     | Sat     |       8 |  0.3608 |  0.1127 |   0.3498 | 0.4625 |
| B3_h56               | F4 27/28     | Sun     |       8 |  0.3813 | -0.0964 |   0.5136 | 0.4172 |
| B3_h56               | CS-QZ pooled | weekday |    1040 |  0.0823 | -0.0169 |   0.5929 | 0.5759 |
| B3_h56               | CS-QZ pooled | Sat     |     212 |  0.0648 | -0.0233 |   0.6161 | 0.5928 |
| B3_h56               | CS-QZ pooled | Sun     |     208 |  0.0683 | -0.0271 |   0.622  | 0.595  |
| B3_h56+H12           | F4 27/28     | weekday |      40 |  0.1507 |  0.1406 |   0.0689 | 0.2095 |
| B3_h56+H12           | F4 27/28     | Sat     |       8 |  0.4327 |  0.2641 |   0.3498 | 0.6139 |
| B3_h56+H12           | F4 27/28     | Sun     |       8 |  0.3694 |  0.0356 |   0.5136 | 0.5492 |
| B3_h56+H12           | CS-QZ pooled | weekday |    1040 |  0.0846 | -0.02   |   0.5929 | 0.5729 |
| B3_h56+H12           | CS-QZ pooled | Sat     |     212 |  0.0614 | -0.015  |   0.6161 | 0.601  |
| B3_h56+H12           | CS-QZ pooled | Sun     |     208 |  0.064  | -0.0178 |   0.622  | 0.6043 |
| B5_route_m10_r50     | F4 27/28     | weekday |      40 |  0.159  |  0.1505 |   0.0689 | 0.2194 |
| B5_route_m10_r50     | F4 27/28     | Sat     |       8 |  0.3463 |  0.0509 |   0.3498 | 0.4007 |
| B5_route_m10_r50     | F4 27/28     | Sun     |       8 |  0.4007 | -0.1525 |   0.5136 | 0.3611 |
| B5_route_m10_r50     | CS-QZ pooled | weekday |    1040 |  0.0819 | -0.0145 |   0.5929 | 0.5784 |
| B5_route_m10_r50     | CS-QZ pooled | Sat     |     212 |  0.064  | -0.0209 |   0.6161 | 0.5952 |
| B5_route_m10_r50     | CS-QZ pooled | Sun     |     208 |  0.067  | -0.0247 |   0.622  | 0.5974 |
| B5_route_m10_r50+H12 | F4 27/28     | weekday |      40 |  0.1241 |  0.1124 |   0.0689 | 0.1813 |
| B5_route_m10_r50+H12 | F4 27/28     | Sat     |       8 |  0.3878 |  0.1818 |   0.3498 | 0.5316 |
| B5_route_m10_r50+H12 | F4 27/28     | Sun     |       8 |  0.3715 | -0.0384 |   0.5136 | 0.4752 |
| B5_route_m10_r50+H12 | CS-QZ pooled | weekday |    1040 |  0.0841 | -0.0175 |   0.5929 | 0.5753 |
| B5_route_m10_r50+H12 | CS-QZ pooled | Sat     |     212 |  0.0609 | -0.0126 |   0.6161 | 0.6035 |
| B5_route_m10_r50+H12 | CS-QZ pooled | Sun     |     208 |  0.0629 | -0.0153 |   0.622  | 0.6067 |

## Day-of-week factors for train 27 at the F4 cutoff

| dow               |   raw mean ratio |   trips 27 |   B3 factor |   H12 factor |
|:------------------|-----------------:|-----------:|------------:|-------------:|
| 0                 |            0.314 |          3 |     0.743   |      0.551   |
| 1                 |            0.721 |          3 |     0.895   |      0.772   |
| 2                 |            0.442 |          3 |     0.791   |      0.672   |
| 3                 |            0.397 |          3 |     0.774   |      0.615   |
| 4                 |            0.492 |          3 |     0.809   |      0.636   |
| 5                 |            2.956 |          3 |     1.734   |      2.206   |
| 6                 |            2.017 |          2 |     1.291   |      1.7     |
| Sun/weekday ratio |          nan     |        nan |     1.60892 |      2.61861 |

## Method in plain terms

B3 multiplies a train's level by a day-of-week factor. That factor is the train's average ratio of trip occupancy to its monthly mean for that weekday, pulled toward 1 (no weekday effect) as if 5 extra trips had a ratio of 1. At the F4 cutoff, train 27 has **3 trips per weekday**, so the pull toward 1 dominates. The Saturday ratio of 2.96 becomes a factor of 1.73.

H12 (`src/ady/dow_pool.py`) pulls the factor toward a **route factor** instead of toward 1. The route factor pools the route's daily-service trains (27 + 28 → 6 trips per weekday), and is itself still shrunk toward 1. Two rules were fixed before any H12 score was seen:
- **Daily-service rule.** A train is pooled only if its least frequent weekday has ≥ 0.5× the trips of its most frequent weekday. This is decided from the history schedule.
- **Strength.** The same mf = 5 as B3. No new tuned parameter.

Weekend and irregular trains (709/710, 71–74, 735/736) keep B3's factor bit for bit (tested). That is why every CS-QB score and every 709/710 score is identical to the matching non-H12 model.

## Decision: **reject for promotion. B3_h56 stays champion.**

**B3_h56 + H12**
- **Does not pass.** F4 on 27/28 improves from 0.256 to 0.250, but the CI spans 0 (−0.036 … +0.024).
- CS-QZ-25-11 is significantly worse (+0.0006 … +0.0036). Pooled CS-QZ is worse even with the Bonferroni-adjusted CI.
- mean3_warm is 0.1043 vs 0.1042. F1, F3, F2 and the core trains are unchanged to within 0.0001.
- There is no main-fold gain to promote.

**B5_route_m10_r50 + H12**
- **The strongest 27/28 evidence so far.** F4 on 27/28 goes from 0.256 to 0.229, and F4 from 0.160 to 0.147. Both CIs stay below 0 after the Bonferroni adjustment over 3 challengers.
- But it inherits every B5 guardrail loss unchanged: F2-warm is worse (CI), CS-QB-25-03 and -25-11 are worse by +0.01 … +0.025, and CS-QZ-25-03 is marginally worse.
- It fails the promotion rule (mean3_warm 0.1043) and the guardrail condition.

## Why H12 only half works: direction asymmetry

27 and 28 are opposite directions with mirrored weekend peaks:

| Train | Direction | Weekday share of monthly mean | Sat | Sun |
|---|---|---|---|---|
| 27 | Gəncə→Qəbələ | 0.3–0.7 | **2.96** | 2.02 |
| 28 | Qəbələ→Gəncə | 0.5–0.9 | 1.82 | **2.56** |

Out on Saturday, back on Sunday. Pooling at the route level fixes the part the two directions share: the weekday dip. Weekday bias goes from +0.18 to +0.14. But it averages away the part they don't share, so Saturday bias goes from +0.11 to **+0.26**. On the Qazax route, the trains also differ from each other (733 vs 731, same direction). That explains the small CS-QZ loss.

The remaining 27/28 weekday bias (+0.11 … +0.14, with actual 0.07) is still mostly the **level**. It is the same unresolved level-prior question as exp 1 (F-21).

## Reproduce

```
cd ~/Projects/ady-datarace && uv run pytest -q          # 44 tests
uv run python scripts/run_phase3_exp2.py                # ~30 s, ~175 MB, appends 2 ledger rows (E041, E042 on first run)
```

## Review corrections (2026-11-20, Codex review C2C-001)

Appended after an independent review. The results above are unchanged and kept as originally written. Details and the diagnostics are in `reports/phase3_exp2_review.md`.

1. **Isolation (P1-01).** The text above says H12 swaps the day-of-week factor and that non-pooled trains "keep B3's factor exactly". The factor *table* claim is correct and tested. But the run is a **coupled recalibration**:
   - the holiday factor, trip levels, `glob` and every train level are re-estimated after the swap;
   - pooling also applies to every daily-service train (4–6 per fold, including core 731–734), not only 27/28;
   - so non-pooled predictions are not bit-identical (max |Δ| 1.7e-5).
   - The scores are those of the full recalibrated H12 pipeline, not a factor-only effect.
2. **Per-train diagnostics (P1-02).** 27 and 28 are now reported separately. The "direction asymmetry" explanation of the Saturday loss is **not supported per train**: Saturday bias rises for both directions. The better-supported reading is that the too-high 27/28 level (weekday bias +0.12…+0.20) is multiplied by the larger weekend factors.
3. **CIs (P1-03).** B5+H12's significant gain over B3 on F4 27/28 is mainly B5's. The H12 increment over B5 spans 0 (v2, 97.5%: −0.040…+0.020). The CS-QB "✓" for H12 configs are 1e-6-scale artifacts of item 1.
4. **Calendar (P1-04).** The four-way table above is calendar v1. A v2 B3+H12 score was missing; it is now recorded as **E053 (exploratory)** with the same verdict.
5. **Verdict unchanged:** H12 is not promoted, and B3_h56 (calendar v2) stays champion.
