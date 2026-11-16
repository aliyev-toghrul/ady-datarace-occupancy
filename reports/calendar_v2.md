# Calendar v2 (final audit A-1): correction and same-calendar re-evaluation

## 1. Pre-registration (committed before any calendar-v2 model score)

### What changed (`src/ady/calendar.py`, `CALENDAR_VERSION = "v2"`; v1 kept frozen as `version="v1"`)
Every item was checked against the original official pages (sosial.gov.az production calendars 2024, 2025 and 2026, approved 2023-12-15, 2024-12-16 and 2025-12-11, all before the 2026-03-01 cutoff). Each item's source sentence was found verbatim in the downloaded page text:

| Item | Source sentence (excerpt) |
|---|---|
| 20 January is a holiday every year | "aşağıdakı günlər iş günü hesab edilmir: … 20 yanvar – Ümumxalq hüzn günü" (2024, 2025 and 2026 pages) |
| Rest days 2024-11-11 | "beşgünlük iş həftəsində 3,4,5 yanvar, 25 və 26 mart, 18 və 19 iyun, 11 noyabr tarixləri … istirahət günləridir" |
| Rest days 2025-01-03, 03-10, 06-16, 11-10, 11-11 | "beşgünlük iş həftəsində 3 yanvar, 10, 25 və 26 mart, 1 aprel, 9, 16 iyun, 10 və 11 noyabr tarixləri … istirahət günləridir" |
| Rest days 2026-03-09, 05-11 | "beşgünlük iş həftəsində 9, 25, 26, 27 və 30 mart, 11, 29 may, 10 noyabr tarixləri … istirahət günləridir" |
| Election day 2024-02-07 (non-working, not a holiday) | "2024-cü ilin 7 fevral tarixi növbədənkənar … Prezidenti seçkiləri günü elan edilmişdir ki, həmin gün iş günü hesab edilmir" |
| Election day 2025-01-29 (non-working, not a holiday) | "2025-ci ilin 29 yanvar tarixi Bələdiyyə seçkiləri günü elan edilmişdir ki, həmin gün iş günü hesab edilmir" |
| Working-day override 2024-01-07 (Sunday) | "beşgünlük iş həftəsində 7 yanvar tarixi iş günüdür" |
| **Not** encoded: 2024-12-23 | the 2024 page uses it only "rəsmi elan olunanadək şərti olaraq" as a placeholder; the election was held on 2025-01-29 |

- **Assumption:** five-day work week, unchanged from v1.
- **Effect on the calendar** (tested in `test_calendar_v2_*`):
  - nonwork/holiday flags change on exactly these 13 dates, plus the holiday flag on Saturday 2024-01-20;
  - day-types change on 48 dates in 2024-01 … 2026-06, because of new 3–4-day blocks and their pre_long/post_long neighbours;
  - 199 train trips and 80 test trips (27/28: 24, 731–734: 48, 709/710: 8) fall on changed dates.

### Decision on adopting the calendar (fixed now)
**v2 becomes the project calendar regardless of its validation score.** It encodes official pre-cutoff facts. Keeping v1 because it scored better would be a fold-driven choice of facts. **The champion model stays B3_h56**, now on calendar v2. v1 vs v2 scores are reported as information only (the calendar effect).

### Re-evaluation (protocol v3, unchanged folds, metric, weights and promotion rule)

| # | Config | Role |
|---|---|---|
| 1 | B3_h56 | v2 reference / champion |
| 2 | B3_h56_nohol (`holiday: False`) | **control**: its predictions don't use day-type, so v1 and v2 must be bit-identical |
| 3 | B3_h56 + H11 | candidate, vs v2 B3 |
| 4 | B5_route_m10_r50 | diagnostic, vs v2 B3 |
| 5 | B5_route_m10_r50 + H12 | 27/28 second-selection evidence, vs v2 B5_r50 and v2 B3 |

- **Not rerun:** H13 (rejected for a mechanism failure), H11b (needs its own pre-registration after this), GBM (rejected).
- **Calendar effect.** Each model is also scored on v1 in the same process, by swapping `baselines._CAL`. Reported: v2 − v1 per fold, trip bootstrap, and the share of predictions changed.
- **Bootstrap.** Paired trip bootstrap, candidate − matching base, both on v2. Negative = better. 2000 resamples, seed 0. 95% per fold. Main folds are bootstrapped on warm rows (the mean3_warm basis).
- **Multiplicity.** Bonferroni over the 2 candidates (H11, B5r50 + H12), so 97.5% on their primary targets:
  - H11: 709/710 pooled over F3/F2/F4, and the test-like subset;
  - B5r50 + H12: F4 27+28 and pooled CS-QZ.
- **Promotion rule (unchanged):**
  1. mean3_warm improves, with CI < 0 on ≥ 2 of F1/F3/F2 and none > 0;
  2. the cold-start gate holds;
  3. no significant guardrail damage;
  4. tests pass and a rerun is identical.
- **Ledger.** New rows only, tagged `"calendar": "v2"` in the config. E001–E046 are untouched and stay reproducible with `version="v1"` (test `test_calendar_v1_reproduces_historical_champion_score`).

## 2. Results

`scripts/run_calendar_v2.py` at git `d93ea87`, 2026-11-16 19:59. Wall 23 s (v2, v1 and a v2 rerun), peak RSS 183 MB, 4 CPUs. v2 rerun identical: **True**.
Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI < 0, ✗ = CI > 0.

### Calendar v2 scores (official WRMSE)

|                      |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_27 |   F4_28 |   F4_27+28 |   CSR_all |   CSQZ_pool |   CSQB_pool |   CS_pool |   F1_hol |   F1_norm |   F2_hol |   F2_norm |
|:---------------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|--------:|-----------:|----------:|------------:|------------:|----------:|---------:|----------:|---------:|----------:|
| B3_h56               |   0.1226 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1604 |  0.2323 |  0.2781 |     0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.1089 |   0.1498 |    0.1038 |   0.1481 |    0.1981 |
| B3_h56_nohol         |   0.1221 |   0.092  |   0.1938 |    0.1011 |       0.1051 |   0.1638 |  0.2458 |  0.2817 |     0.2644 |    0.0799 |      0.0783 |      0.2622 |    0.1083 |   0.1461 |    0.1058 |   0.1687 |    0.1971 |
| B3_h56+H11           |   0.1226 |   0.0876 |   0.1951 |    0.0932 |       0.1011 |   0.1593 |  0.2334 |  0.2788 |     0.2571 |    0.0805 |      0.0789 |      0.2633 |    0.1089 |   0.1498 |    0.1038 |   0.1433 |    0.2014 |
| B5_route_m10_r50     |   0.1223 |   0.0892 |   0.1933 |    0.0982 |       0.1032 |   0.1531 |  0.2128 |  0.2663 |     0.2411 |    0.0805 |      0.0783 |      0.2703 |    0.1101 |   0.1495 |    0.1036 |   0.1521 |    0.1985 |
| B5_route_m10_r50+H12 |   0.1224 |   0.0892 |   0.1933 |    0.0981 |       0.1032 |   0.1468 |  0.2099 |  0.2456 |     0.2284 |    0.0804 |      0.0792 |      0.2703 |    0.1105 |   0.1496 |    0.1035 |   0.1521 |    0.1985 |

### Calendar v2 guardrails

|                      |   F1_core |   F3_core |   F2_core |   F4_core |   F1_709 |   F3_709 |   F2_709 |   F4_709 |   F1_early |   F1_late |   F2_early |   F2_late |
|:---------------------|----------:|----------:|----------:|----------:|---------:|---------:|---------:|---------:|-----------:|----------:|-----------:|----------:|
| B3_h56               |    0.0906 |    0.0707 |    0.0629 |    0.0598 |   0.2424 |   0.1821 |   0.2484 |   0.2369 |     0.1381 |    0.1117 |     0.0814 |    0.2277 |
| B3_h56_nohol         |    0.0881 |    0.0703 |    0.0633 |    0.0597 |   0.2465 |   0.1884 |   0.2667 |   0.2261 |     0.1355 |    0.1128 |     0.0876 |    0.2281 |
| B3_h56+H11           |    0.0906 |    0.0704 |    0.0631 |    0.0599 |   0.2424 |   0.169  |   0.2341 |   0.2126 |     0.1381 |    0.1117 |     0.0885 |    0.2296 |
| B5_route_m10_r50     |    0.0906 |    0.0703 |    0.0631 |    0.0602 |   0.2415 |   0.1763 |   0.2551 |   0.2413 |     0.1378 |    0.1115 |     0.0805 |    0.2288 |
| B5_route_m10_r50+H12 |    0.0906 |    0.0703 |    0.063  |    0.0601 |   0.2415 |   0.1763 |   0.2551 |   0.2413 |     0.1377 |    0.1116 |     0.0804 |    0.2288 |

### Calendar v2 cold-start scenarios

|                      |   CS-QZ-25-03_all |   CS-QZ-25-07_all |   CS-QZ-25-11_all |   CS-QB-25-03_all |   CS-QB-25-07_all |   CS-QB-25-11_all |
|:---------------------|------------------:|------------------:|------------------:|------------------:|------------------:|------------------:|
| B3_h56               |            0.0923 |            0.0689 |            0.0736 |            0.2912 |            0.206  |            0.2834 |
| B3_h56_nohol         |            0.09   |            0.069  |            0.0743 |            0.2897 |            0.2065 |            0.2816 |
| B3_h56+H11           |            0.0923 |            0.0689 |            0.0736 |            0.2912 |            0.206  |            0.2834 |
| B5_route_m10_r50     |            0.0923 |            0.0684 |            0.0722 |            0.3041 |            0.192  |            0.3003 |
| B5_route_m10_r50+H12 |            0.0929 |            0.068  |            0.0745 |            0.3041 |            0.192  |            0.3003 |

### Calendar effect per model (v2 − v1, same model, same scoring rows)

|                      |   share_pred_changed |   max_abs_change |   mean3_warm v1 |   mean3_warm v2 |   F1 hol v1 |   F1 hol v2 |   F2 hol v1 |   F2 hol v2 |
|:---------------------|---------------------:|-----------------:|----------------:|----------------:|------------:|------------:|------------:|------------:|
| B3_h56               |                    1 |           0.1751 |          0.1042 |          0.1033 |      0.1517 |      0.1498 |      0.1554 |      0.1481 |
| B3_h56_nohol         |                    0 |           0      |          0.1051 |          0.1051 |      0.1461 |      0.1461 |      0.1687 |      0.1687 |
| B3_h56+H11           |                    1 |           0.1751 |          0.1022 |          0.1011 |      0.1517 |      0.1498 |      0.1515 |      0.1433 |
| B5_route_m10_r50     |                    1 |           0.175  |          0.1043 |          0.1032 |      0.1518 |      0.1495 |      0.1591 |      0.1521 |
| B5_route_m10_r50+H12 |                    1 |           0.1761 |          0.1043 |          0.1032 |      0.1519 |      0.1496 |      0.1592 |      0.1521 |

Trip bootstrap of v2 − v1 per fold:

|                      | F1               | F3               | F2                 | F4               | CSR              |
|:---------------------|:-----------------|:-----------------|:-------------------|:-----------------|:-----------------|
| B3_h56               | -0.0041..+0.0020 | -0.0001..+0.0001 | -0.0020..+0.0002   | -0.0001..+0.0001 | -0.0010..+0.0005 |
| B3_h56_nohol         | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000   | +0.0000..+0.0000 | +0.0000..+0.0000 |
| B3_h56+H11           | -0.0041..+0.0020 | -0.0001..+0.0001 | -0.0020..-0.0000 ✓ | -0.0002..+0.0001 | -0.0010..+0.0005 |
| B5_route_m10_r50     | -0.0044..+0.0016 | -0.0002..+0.0001 | -0.0020..+0.0001   | -0.0001..+0.0002 | -0.0010..+0.0005 |
| B5_route_m10_r50+H12 | -0.0044..+0.0016 | -0.0002..+0.0001 | -0.0020..+0.0001   | -0.0001..+0.0002 | -0.0010..+0.0005 |

### Same-calendar (v2) comparisons, 95%: main folds on warm rows

|                                         | F1 warm            | F3 warm            | F2 warm            | F4                 | CSR                | CS-QZ-25-03        | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F1_709             | F1_core            | F3_709             | F3_709_in_window   | F3_core            | F2_709             | F2_709_in_window   | F2_709_after_window   | F2_core            | F4_709             | F4_709_after_window   | F4_core          | F4_27+28           | better/worse   |
|:----------------------------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:----------------------|:-------------------|:-------------------|:----------------------|:-----------------|:-------------------|:---------------|
| B3_h56+H11 − B3_h56                     | +0.0000..+0.0000   | -0.0062..-0.0002 ✓ | -0.0093..+0.0032   | -0.0037..+0.0013   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | -0.0254..+0.0002   | -0.0254..+0.0002   | -0.0004..-0.0002 ✓ | -0.0389..+0.0128   | -0.0296..+0.0294   | -0.0525..+0.0150      | +0.0001..+0.0003 ✗ | -0.0500..+0.0113   | -0.0500..+0.0113      | -0.0000..+0.0001 | +0.0002..+0.0016 ✗ | 2/2            |
| B5_route_m10_r50 − B3_h56               | -0.0003..-0.0002 ✓ | -0.0025..-0.0008 ✓ | +0.0003..+0.0030 ✗ | -0.0152..-0.0000 ✓ | -0.0000..-0.0000 ✓ | +0.0000..+0.0000 ✗ | -0.0009..-0.0001 ✓ | -0.0016..-0.0012 ✓ | +0.0114..+0.0140 ✗ | -0.0173..-0.0101 ✓ | +0.0084..+0.0245 ✗ | -0.0010..-0.0008 ✓ | -0.0000..-0.0000 ✓ | -0.0090..-0.0022 ✓ | -0.0090..-0.0022 ✓ | -0.0005..-0.0003 ✓ | +0.0014..+0.0116 ✗ | -0.0127..+0.0091   | +0.0031..+0.0143 ✗    | +0.0001..+0.0003 ✗ | -0.0001..+0.0072   | -0.0001..+0.0072      | -0.0001..+0.0008 | -0.0313..-0.0011 ✓ | 13/7           |
| B5_route_m10_r50+H12 − B5_route_m10_r50 | -0.0001..+0.0001   | -0.0001..+0.0001   | -0.0001..+0.0000   | -0.0190..+0.0074   | -0.0002..+0.0001   | -0.0000..+0.0012   | -0.0006..-0.0001 ✓ | +0.0007..+0.0038 ✗ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0001..+0.0002   | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0001..+0.0002   | -0.0000..-0.0000 ✓ | -0.0000..+0.0000   | -0.0000..-0.0000 ✓    | -0.0002..+0.0001   | +0.0000..+0.0000 ✗ | +0.0000..+0.0000 ✗    | -0.0002..+0.0001 | -0.0368..+0.0147   | 9/3            |
| B5_route_m10_r50+H12 − B3_h56           | -0.0003..-0.0001 ✓ | -0.0024..-0.0007 ✓ | +0.0002..+0.0030 ✗ | -0.0218..-0.0052 ✓ | -0.0003..+0.0001   | -0.0000..+0.0013   | -0.0012..-0.0005 ✓ | -0.0006..+0.0023   | +0.0114..+0.0140 ✗ | -0.0173..-0.0101 ✓ | +0.0084..+0.0245 ✗ | -0.0010..-0.0008 ✓ | -0.0001..+0.0001   | -0.0090..-0.0022 ✓ | -0.0090..-0.0022 ✓ | -0.0005..-0.0002 ✓ | +0.0014..+0.0116 ✗ | -0.0127..+0.0091   | +0.0031..+0.0143 ✗    | +0.0000..+0.0002 ✗ | -0.0001..+0.0072   | -0.0001..+0.0072      | -0.0002..+0.0007 | -0.0445..-0.0117 ✓ | 10/6           |

### Primary targets, Bonferroni over 2 candidates (97.5% CI)

|                                         | 709 F3+F2+F4     | 709 test-like    | F4 27+28           | CS-QZ pooled       |
|:----------------------------------------|:-----------------|:-----------------|:-------------------|:-------------------|
| B3_h56+H11 − B3_h56                     | -0.0297..+0.0030 | -0.0534..+0.0176 | nan                | nan                |
| B5_route_m10_r50+H12 − B5_route_m10_r50 | nan              | nan              | -0.0399..+0.0203   | +0.0002..+0.0014 ✗ |
| B5_route_m10_r50+H12 − B3_h56           | nan              | nan              | -0.0464..-0.0096 ✓ | -0.0003..+0.0008   |

### For reference: the same models on calendar v1 (reproduces E-rows up to rounding)

|                      |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_27 |   F4_28 |   F4_27+28 |   CSR_all |   CSQZ_pool |   CSQB_pool |   CS_pool |   F1_hol |   F1_norm |   F2_hol |   F2_norm |
|:---------------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|--------:|-----------:|----------:|------------:|------------:|----------:|---------:|----------:|---------:|----------:|
| B3_h56               |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1042 |   0.1603 |  0.2324 |  0.2781 |     0.2563 |    0.0807 |      0.0781 |      0.2619 |    0.1083 |   0.1517 |    0.1044 |   0.1554 |    0.1983 |
| B3_h56_nohol         |   0.1221 |   0.092  |   0.1938 |    0.1011 |       0.1051 |   0.1638 |  0.2458 |  0.2817 |     0.2644 |    0.0799 |      0.0783 |      0.2622 |    0.1083 |   0.1461 |    0.1058 |   0.1687 |    0.1971 |
| B3_h56+H11           |   0.1238 |   0.0876 |   0.1961 |    0.0951 |       0.1022 |   0.1593 |  0.2335 |  0.2789 |     0.2572 |    0.0807 |      0.0781 |      0.2619 |    0.1083 |   0.1517 |    0.1044 |   0.1515 |    0.2016 |
| B5_route_m10_r50     |   0.1239 |   0.0892 |   0.1941 |    0.0998 |       0.1043 |   0.1531 |  0.2128 |  0.2664 |     0.2411 |    0.0806 |      0.0775 |      0.2693 |    0.1096 |   0.1518 |    0.1045 |   0.1591 |    0.1986 |
| B5_route_m10_r50+H12 |   0.1239 |   0.0892 |   0.1941 |    0.0998 |       0.1043 |   0.1467 |  0.21   |  0.2456 |     0.2285 |    0.0806 |      0.0783 |      0.2693 |    0.1099 |   0.1519 |    0.1044 |   0.1592 |    0.1986 |


## 3. Decisions

| Model (all on calendar v2) | Verdict | Key evidence vs v2 B3_h56 |
|---|---|---|
| **B3_h56** | **champion, unchanged model; calendar v2 adopted** | v2 vs v1: mean3_warm 0.1042 → **0.1033**; F1 0.1238 → 0.1226; F2 warm 0.0981 → 0.0964; holiday days F1 0.152 → 0.150, F2 0.155 → 0.148. Per-fold CIs span 0. Adopted per the pre-registration (official facts), not because of the score |
| B3_h56_nohol | **control passed** | 0% of predictions changed between v1 and v2. The other models' v2 − v1 differences are therefore caused by the calendar alone |
| B3_h56 + H11 | **INCONCLUSIVE, strong positive lean (unchanged from v1)** | mean3_warm 0.1033 → **0.1011**. F3 warm CI −0.0062 … −0.0002 ✓; F2 warm −0.0093 … +0.0032; F1 inert by construction. Small CI > 0 side effects remain: F2 core +0.0001 … +0.0003, F4 27/28 +0.0002 … +0.0016. 709/710 pooled 97.5% CI −0.030 … +0.003. The 2-of-3 main-fold rule is not met |
| B5_route_m10_r50 | **not promoted** | F2 warm ✗ (+0.0003 … +0.0030); CS-QB-25-03 ✗ and -25-11 ✗; F1 and F3 warm ✓ (F1 tiny). mean3_warm 0.1032 vs 0.1033 |
| B5_route_m10_r50 + H12 | **not promoted** (27/28 evidence holds) | F4 27+28: 0.2562 → **0.2284**, 97.5% CI −0.046 … −0.010 ✓. Still F2 warm ✗ and CS-QB-03/-11 ✗. vs v2 B5r50: pooled CS-QZ worse (97.5% CI > 0) |

**Conclusion.** The correction is a consistent small gain. It matters most on holiday-adjacent days, and two of those blocks fall inside the test windows (7–9 March, 9–11 May 2026). It does **not** change any verdict: B3_h56 stays champion, H11 stays INCONCLUSIVE with a strong positive lean, and B5r50 + H12 stays a diagnostic with unresolved guardrail losses.

## 4. Reproduce

```
cd ~/Projects/ady-datarace && uv run pytest -q -k calendar   # 22 calendar tests, incl. v1 reproduces E008
uv run pytest -q                                            # full suite: 84 tests
uv run python scripts/run_calendar_v2.py                    # ~25 s, ~185 MB; appends section 2 + 5 ledger rows
```

Calendar, tests, pre-registration and runner: `d93ea87`, committed before the first v2 score.
