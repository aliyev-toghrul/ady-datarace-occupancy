# Phase 3, H11: 709/710 reduced-trainset regime

## 1. Pre-registration (committed before any H11 score was computed)

### The regime: what is documented and what is available when
- **Organizer data description** (`~/INFO_datarace.md`, line 116; `specs/competition_intelligence.md`, regime table): "709 və 710 … 2025-ci ilin aprel–noyabr aylarında … daha az yerli tərkiblə işləyib". Trains 709/710 ran with fewer domestic cars in Apr–Nov 2025.
- **Why it distorts occupancy.** Occupancy is measured against a **fixed** capacity per train (data description, line 77). Fewer cars therefore cap passengers and lower occupancy, with no change in demand.
- **Window.** 2025-04-01 … 2025-11-30 (`baselines.REDUCED_709`, already in the code since Phase 1). It covers whole calendar months.
- **Availability.** The window is part of the competition's own description of the training data, so it is available at inference time (2026-03-01). Every test row (Mar–Jun 2026) lies **outside** the window.
- **Magnitude.** The size of the regime effect is **not published**. It must be estimated from history before each cutoff.

### Inspection of history only (no evaluation labels, no model scores)

ρ is the estimated regime ratio, defined below. The table shows ρ and the months that qualify at each cutoff (`regime.regime_ratio` on `split(...)[0]`):

| Cutoff | ρ | regime months | normal months |
|---|---|---|---|
| F1 (2025-03-01) | 1 (undefined) | 0 | 9 |
| F3 (2025-07-01) | 0.772 | 3 | 10 |
| F2 (2025-11-01) | 0.719 | 7 | 10 |
| F4 (2026-02-01) | 0.730 | 8 | 12 |
| CSR, all CS-QZ, all CS-QB | 1 (undefined) | — | — |
| **test (2026-03-01)** | **0.721** | 8 | 12 |

At the test cutoff, **39%** of B3's recency weight for the 709/710 level comes from regime months. With ρ ≈ 0.72, B3's 709/710 test level is therefore about 10% too low (1 − (0.61 + 0.39 × 0.72) ≈ 0.11). The feature matters for the test.

**Consequence for the motivation in the handoff.** H11 **cannot change any CS-QB scenario**. Each one truncates 709/710 to its last 49 days, so there is never both a regime and a normal reference, and ρ = 1. In CS-QZ the control trains are truncated, with the same result. **The handoff's hope that H11 would remove B5's CS-QB losses is refuted by construction.** H11 is tested for its own value on 709/710 (9% of test weight), not as a fix for B5.

### Feature (implemented in `src/ady/regime.py`, wired as `cfg["regime"]` in `route_prior`)

```
rho = exp( wavg_{regime months} log(L709/Lctrl) − wavg_{normal months} log(L709/Lctrl) )
```

- **L709 and Lctrl.** L709 is the mean trip occupancy of 709/710 in a calendar month. Lctrl is the same for the control trains 731–734: same network, daily service, so they absorb season and trend.
- **Weights:** the number of 709/710 trips in the month.
- **Months used:** from 2024-06-14 (daily service), before the cutoff, with ≥ 3 trips of 709/710 and ≥ 10 control trips.
- **Defined only if** ≥ 2 regime months and ≥ 2 normal months qualify. Otherwise ρ = 1.
- **History side.** 709/710 trip levels inside the window are divided by ρ. Day-of-week, holiday and profile factors are ratios within a month, so the regime cancels out of them and they are unchanged.
- **Target side.** A predicted 709/710 row whose own date lies inside the window is multiplied by ρ. This uses the row's own `train_n` and `trip_date` plus the published window, so it is row-local (D2).
  - In validation this is the analog of the test forecaster knowing its target regime, which is "normal".
  - On test it never fires.
- **Fixed constants:** thresholds 3, 10 and 2 months, the log-ratio form and the control group. They were chosen from the design, before scoring. No grid.
- **Side effect.** The network mean `glob` used in the level shrinkage moves slightly, because the 709/710 levels change. All trains can move by a small amount. This is part of the feature and is reported.

### Comparisons (fixed)
1. B3_h56
2. **B3_h56 + H11** (candidate)
3. B5_route_m10_r50 (diagnostic reference)
4. **B5_route_m10_r50 + H11** (interaction diagnostic)

H12 and H13 are not included: rejected, and unrelated to 709/710.

### Metrics and decision rule
- **Primary (H11-specific):** 709/710 WRMSE on F3, F2 and F4, per fold and pooled. **Test-like subset:** 709/710 target rows **outside** the window, with regime months in history (F2 Dec–Feb plus F4), which is the exact test situation.
- **Guardrails (protocol v3):**
  - F1, F2 warm, F3, F4, mean3_warm;
  - core 731–734 on every fold;
  - 27/28 on F4;
  - CSR, each CS-QZ and each CS-QB, and the pooled CS scores. These are expected to be identical, which serves as a check.
- **Bootstrap.** Paired trip bootstrap, candidate − matching base (B3+H11 − B3, B5r50+H11 − B5r50), negative = better, 2000 resamples, seed 0. 95% per fold. Bonferroni over 2 candidates (97.5%) on the primary targets.
- **Promotion (unchanged protocol rule):**
  1. mean3_warm improves, with CI < 0 on ≥ 2 of F1/F3/F2 and none clearly above 0;
  2. the cold-start gate holds;
  3. no significant guardrail damage;
  4. tests pass and a rerun is identical.
  - F1 cannot change (ρ undefined), so the rule needs CI < 0 on **both** F3 and F2. 709/710 are about 9% of scored trips, so this bar is hard to clear even for a real 709/710 improvement. If H11 improves the primary targets without meeting the rule, the verdict is INCONCLUSIVE, not PROMOTE.
- **Expected mechanism if right:**
  - F3: no 709/710 bias fix on regime targets from the target-side ρ alone, because history is mostly regime too. Small change.
  - F2 Dec–Feb and F4: the 709/710 level rises by about 10%, so bias is less negative.
  - F2 Nov: prediction × ρ.
  - Everything else: |Δ| < 0.001.
- **Expected cost:** < 1 min, < 200 MB.

## 2. Results

`scripts/run_phase3_h11.py` at git `3b71ed8`, 2026-11-16 19:40. Wall 47 s, peak RSS 137 MB, 4 CPUs. Deterministic rerun identical: {'B3_h56+H11': True, 'B5_route_m10_r50+H11': True}.
Sign convention: CI of WRMSE(candidate) − WRMSE(matching base). Negative = better. ✓ = CI < 0, ✗ = CI > 0.

### ρ at each cutoff (history only)

|                   |    rho |
|:------------------|-------:|
| F1                | 1      |
| F3                | 0.7716 |
| F2                | 0.719  |
| F4                | 0.7302 |
| CSR               | 1      |
| CS-QZ-25-03       | 1      |
| CS-QZ-25-07       | 1      |
| CS-QZ-25-11       | 1      |
| CS-QB-25-03       | 1      |
| CS-QB-25-07       | 1      |
| CS-QB-25-11       | 1      |
| test (2026-03-01) | 0.7212 |

### Scores (official WRMSE)

|                      |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_GQ |   CSR_all |   CSQZ_pool |   CSQB_pool |   CS_pool |
|:---------------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|----------:|------------:|------------:|----------:|
| B3_h56               |   0.1238 |   0.0908 |   0.1934 |    0.0981 |       0.1042 |   0.1603 |  0.2563 |    0.0807 |      0.0781 |      0.2619 |    0.1083 |
| B3_h56+H11           |   0.1238 |   0.0876 |   0.1961 |    0.0951 |       0.1022 |   0.1593 |  0.2572 |    0.0807 |      0.0781 |      0.2619 |    0.1083 |
| B5_route_m10_r50     |   0.1239 |   0.0892 |   0.1941 |    0.0998 |       0.1043 |   0.1531 |  0.2411 |    0.0806 |      0.0775 |      0.2693 |    0.1096 |
| B5_route_m10_r50+H11 |   0.1239 |   0.0875 |   0.1961 |    0.0951 |       0.1021 |   0.1512 |  0.2414 |    0.0806 |      0.0775 |      0.2693 |    0.1096 |

### Guardrails: core, 709/710, horizon

|                      |   F1_core |   F3_core |   F2_core |   F4_core |   F1_709 |   F3_709 |   F2_709 |   F4_709 |   F1_early |   F1_late |   F3_early |   F3_late |   F2_early |   F2_late |
|:---------------------|----------:|----------:|----------:|----------:|---------:|---------:|---------:|---------:|-----------:|----------:|-----------:|----------:|-----------:|----------:|
| B3_h56               |    0.0914 |    0.0708 |    0.0626 |    0.0598 |   0.2452 |   0.1819 |   0.2561 |   0.2364 |     0.1404 |    0.1121 |     0.0898 |    0.0914 |     0.0871 |    0.2277 |
| B3_h56+H11           |    0.0914 |    0.0705 |    0.0628 |    0.0598 |   0.2452 |   0.1689 |   0.2428 |   0.2122 |     0.1404 |    0.1121 |     0.0928 |    0.0843 |     0.0937 |    0.2298 |
| B5_route_m10_r50     |    0.0914 |    0.0704 |    0.0628 |    0.0601 |   0.2454 |   0.1762 |   0.2625 |   0.2405 |     0.1405 |    0.1121 |     0.0896 |    0.0889 |     0.0862 |    0.2288 |
| B5_route_m10_r50+H11 |    0.0914 |    0.0703 |    0.0628 |    0.0602 |   0.2454 |   0.1688 |   0.2428 |   0.2108 |     0.1405 |    0.1121 |     0.093  |    0.084  |     0.0937 |    0.2298 |

### Cold-start scenarios (expected identical: ρ undefined)

|                      |   CS-QZ-25-03_all |   CS-QZ-25-07_all |   CS-QZ-25-11_all |   CS-QB-25-03_all |   CS-QB-25-07_all |   CS-QB-25-11_all |
|:---------------------|------------------:|------------------:|------------------:|------------------:|------------------:|------------------:|
| B3_h56               |            0.0898 |            0.069  |            0.0739 |            0.2908 |            0.2004 |            0.2846 |
| B3_h56+H11           |            0.0898 |            0.069  |            0.0739 |            0.2908 |            0.2004 |            0.2846 |
| B5_route_m10_r50     |            0.0899 |            0.0684 |            0.0725 |            0.3029 |            0.1883 |            0.3017 |
| B5_route_m10_r50+H11 |            0.0899 |            0.0684 |            0.0725 |            0.3029 |            0.1883 |            0.3017 |

### 709/710 and guardrail subsets: WRMSE, bias, actual and predicted means

| model                | subset              |   trips |   wrmse |    bias |   actual |   pred |
|:---------------------|:--------------------|--------:|--------:|--------:|---------:|-------:|
| B3_h56               | F1_709              |      76 |  0.2452 |  0.1732 |   0.4503 | 0.6235 |
| B3_h56               | F1_core             |     488 |  0.0914 | -0.0119 |   0.6236 | 0.6117 |
| B3_h56               | F3_709              |      64 |  0.1819 |  0.0668 |   0.4041 | 0.4709 |
| B3_h56               | F3_709_in_window    |      64 |  0.1819 |  0.0668 |   0.4041 | 0.4709 |
| B3_h56               | F3_core             |     492 |  0.0708 | -0.0183 |   0.6051 | 0.5868 |
| B3_h56               | F2_709              |      49 |  0.2561 | -0.0631 |   0.5517 | 0.4886 |
| B3_h56               | F2_709_in_window    |      16 |  0.2211 |  0.0107 |   0.4546 | 0.4653 |
| B3_h56               | F2_709_after_window |      33 |  0.2714 | -0.0989 |   0.5988 | 0.4999 |
| B3_h56               | F2_core             |     480 |  0.0626 |  0.0127 |   0.572  | 0.5847 |
| B3_h56               | F4_709              |       8 |  0.2364 | -0.1257 |   0.6877 | 0.562  |
| B3_h56               | F4_709_after_window |       8 |  0.2364 | -0.1257 |   0.6877 | 0.562  |
| B3_h56               | F4_core             |     112 |  0.0598 |  0.0095 |   0.5627 | 0.5722 |
| B3_h56               | F4_27+28            |      56 |  0.2563 |  0.1342 |   0.1725 | 0.3067 |
| B3_h56+H11           | F1_709              |      76 |  0.2452 |  0.1732 |   0.4503 | 0.6235 |
| B3_h56+H11           | F1_core             |     488 |  0.0914 | -0.0119 |   0.6236 | 0.6117 |
| B3_h56+H11           | F3_709              |      64 |  0.1689 |  0.0084 |   0.4041 | 0.4125 |
| B3_h56+H11           | F3_709_in_window    |      64 |  0.1689 |  0.0084 |   0.4041 | 0.4125 |
| B3_h56+H11           | F3_core             |     492 |  0.0705 | -0.0171 |   0.6051 | 0.588  |
| B3_h56+H11           | F2_709              |      49 |  0.2428 | -0.0067 |   0.5517 | 0.545  |
| B3_h56+H11           | F2_709_in_window    |      16 |  0.2244 | -0.0458 |   0.4546 | 0.4088 |
| B3_h56+H11           | F2_709_after_window |      33 |  0.2512 |  0.0122 |   0.5988 | 0.6111 |
| B3_h56+H11           | F2_core             |     480 |  0.0628 |  0.0143 |   0.572  | 0.5862 |
| B3_h56+H11           | F4_709              |       8 |  0.2122 | -0.0686 |   0.6877 | 0.6191 |
| B3_h56+H11           | F4_709_after_window |       8 |  0.2122 | -0.0686 |   0.6877 | 0.6191 |
| B3_h56+H11           | F4_core             |     112 |  0.0598 |  0.0102 |   0.5627 | 0.5728 |
| B3_h56+H11           | F4_27+28            |      56 |  0.2572 |  0.1362 |   0.1725 | 0.3087 |
| B5_route_m10_r50     | F1_709              |      76 |  0.2454 |  0.1734 |   0.4503 | 0.6237 |
| B5_route_m10_r50     | F1_core             |     488 |  0.0914 | -0.012  |   0.6236 | 0.6117 |
| B5_route_m10_r50     | F3_709              |      64 |  0.1762 |  0.0502 |   0.4041 | 0.4543 |
| B5_route_m10_r50     | F3_709_in_window    |      64 |  0.1762 |  0.0502 |   0.4041 | 0.4543 |
| B5_route_m10_r50     | F3_core             |     492 |  0.0704 | -0.0168 |   0.6051 | 0.5883 |
| B5_route_m10_r50     | F2_709              |      49 |  0.2625 | -0.0843 |   0.5517 | 0.4674 |
| B5_route_m10_r50     | F2_709_in_window    |      16 |  0.2206 | -0.0095 |   0.4546 | 0.4451 |
| B5_route_m10_r50     | F2_709_after_window |      33 |  0.2805 | -0.1206 |   0.5988 | 0.4782 |
| B5_route_m10_r50     | F2_core             |     480 |  0.0628 |  0.0141 |   0.572  | 0.5861 |
| B5_route_m10_r50     | F4_709              |       8 |  0.2405 | -0.1331 |   0.6877 | 0.5546 |
| B5_route_m10_r50     | F4_709_after_window |       8 |  0.2405 | -0.1331 |   0.6877 | 0.5546 |
| B5_route_m10_r50     | F4_core             |     112 |  0.0601 |  0.0126 |   0.5627 | 0.5753 |
| B5_route_m10_r50     | F4_27+28            |      56 |  0.2411 |  0.093  |   0.1725 | 0.2655 |
| B5_route_m10_r50+H11 | F1_709              |      76 |  0.2454 |  0.1734 |   0.4503 | 0.6237 |
| B5_route_m10_r50+H11 | F1_core             |     488 |  0.0914 | -0.012  |   0.6236 | 0.6117 |
| B5_route_m10_r50+H11 | F3_709              |      64 |  0.1688 |  0.0041 |   0.4041 | 0.4082 |
| B5_route_m10_r50+H11 | F3_709_in_window    |      64 |  0.1688 |  0.0041 |   0.4041 | 0.4082 |
| B5_route_m10_r50+H11 | F3_core             |     492 |  0.0703 | -0.0166 |   0.6051 | 0.5885 |
| B5_route_m10_r50+H11 | F2_709              |      49 |  0.2428 | -0.0071 |   0.5517 | 0.5446 |
| B5_route_m10_r50+H11 | F2_709_in_window    |      16 |  0.2245 | -0.0461 |   0.4546 | 0.4085 |
| B5_route_m10_r50+H11 | F2_709_after_window |      33 |  0.2512 |  0.0118 |   0.5988 | 0.6106 |
| B5_route_m10_r50+H11 | F2_core             |     480 |  0.0628 |  0.0143 |   0.572  | 0.5863 |
| B5_route_m10_r50+H11 | F4_709              |       8 |  0.2108 | -0.0643 |   0.6877 | 0.6234 |
| B5_route_m10_r50+H11 | F4_709_after_window |       8 |  0.2108 | -0.0643 |   0.6877 | 0.6234 |
| B5_route_m10_r50+H11 | F4_core             |     112 |  0.0602 |  0.0127 |   0.5627 | 0.5754 |
| B5_route_m10_r50+H11 | F4_27+28            |      56 |  0.2414 |  0.0942 |   0.1725 | 0.2667 |
| B3_h56               | 709_F3+F2+F4        |     nan |  0.2185 |  0.0015 |   0.4826 | 0.4841 |
| B3_h56               | 709_test_like       |     nan |  0.2649 | -0.1042 |   0.6162 | 0.512  |
| B3_h56+H11           | 709_F3+F2+F4        |     nan |  0.2048 | -0.0028 |   0.4826 | 0.4798 |
| B3_h56+H11           | 709_test_like       |     nan |  0.2441 | -0.0036 |   0.6162 | 0.6126 |
| B5_route_m10_r50     | 709_F3+F2+F4        |     nan |  0.2194 | -0.0164 |   0.4826 | 0.4662 |
| B5_route_m10_r50     | 709_test_like       |     nan |  0.2732 | -0.123  |   0.6162 | 0.4931 |
| B5_route_m10_r50+H11 | 709_F3+F2+F4        |     nan |  0.2047 | -0.005  |   0.4826 | 0.4776 |
| B5_route_m10_r50+H11 | 709_test_like       |     nan |  0.2439 | -0.0031 |   0.6162 | 0.6131 |

### Paired trip bootstrap vs the matching base (95%)

|                                         | F1               | F3                 | F2               | F4               | CSR              | CS-QZ-25-03      | CS-QZ-25-07      | CS-QZ-25-11      | CS-QB-25-03      | CS-QB-25-07      | CS-QB-25-11      | F1_709           | F1_core          | F3_709           | F3_709_in_window   | F3_core            | F2_709           | F2_709_in_window   | F2_709_after_window   | F2_core            | F4_709           | F4_709_after_window   | F4_core          | F4_27+28           | better/worse   |
|:----------------------------------------|:-----------------|:-------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-------------------|:-------------------|:-----------------|:-------------------|:----------------------|:-------------------|:-----------------|:----------------------|:-----------------|:-------------------|:---------------|
| B3_h56+H11 − B3_h56                     | +0.0000..+0.0000 | -0.0061..-0.0002 ✓ | -0.0002..+0.0054 | -0.0037..+0.0013 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | -0.0252..+0.0004 | -0.0252..+0.0004   | -0.0004..-0.0002 ✓ | -0.0379..+0.0128 | -0.0277..+0.0259   | -0.0522..+0.0156      | +0.0001..+0.0003 ✗ | -0.0509..+0.0127 | -0.0509..+0.0127      | -0.0000..+0.0001 | +0.0002..+0.0016 ✗ | 2/2            |
| B5_route_m10_r50+H11 − B5_route_m10_r50 | +0.0000..+0.0000 | -0.0041..+0.0007   | -0.0013..+0.0052 | -0.0051..+0.0012 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | -0.0176..+0.0037 | -0.0176..+0.0037   | -0.0000..-0.0000 ✓ | -0.0471..+0.0097 | -0.0163..+0.0180   | -0.0660..+0.0123      | +0.0000..+0.0000 ✗ | -0.0616..+0.0143 | -0.0616..+0.0143      | -0.0000..+0.0000 | -0.0001..+0.0008   | 1/1            |

### Primary targets, Bonferroni over 2 candidates (97.5% CI)

|                                         | 709_F3+F2+F4     | 709_test_like    | F3_709           | F2_709           | F4_709           |
|:----------------------------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|
| B3_h56+H11 − B3_h56                     | -0.0292..+0.0034 | -0.0532..+0.0181 | -0.0273..+0.0029 | -0.0410..+0.0166 | -0.0532..+0.0174 |
| B5_route_m10_r50+H11 − B5_route_m10_r50 | -0.0319..+0.0040 | -0.0668..+0.0167 | -0.0194..+0.0056 | -0.0512..+0.0142 | -0.0641..+0.0199 |

### Interaction candidate vs champion (95%)

|                               | F1                 | F3                 | F2               | F4                 | CSR                | CS-QZ-25-03        | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        |
|:------------------------------|:-------------------|:-------------------|:-----------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|
| B5_route_m10_r50+H11 − B3_h56 | +0.0000..+0.0001 ✗ | -0.0065..-0.0001 ✓ | -0.0002..+0.0054 | -0.0175..-0.0015 ✓ | -0.0000..-0.0000 ✓ | +0.0001..+0.0001 ✗ | -0.0010..-0.0001 ✓ | -0.0016..-0.0012 ✓ | +0.0107..+0.0133 ✗ | -0.0154..-0.0083 ✓ | +0.0088..+0.0245 ✗ |

### Monthly 709/710 vs control levels behind ρ (full history, aggregate)

| trip_date   |   L_reg |   L_ctrl |   n_reg |   n_ctrl |   log_ratio | regime   | used   |
|:------------|--------:|---------:|--------:|---------:|------------:|:---------|:-------|
| 2024-06     |   0.742 |    0.661 |      12 |       68 |       0.115 | False    | True   |
| 2024-07     |   0.764 |    0.678 |      16 |      124 |       0.12  | False    | True   |
| 2024-08     |   0.78  |    0.678 |      18 |      124 |       0.14  | False    | True   |
| 2024-09     |   0.491 |    0.652 |      18 |      120 |      -0.285 | False    | True   |
| 2024-10     |   0.605 |    0.619 |       8 |      124 |      -0.024 | False    | True   |
| 2024-11     |   0.509 |    0.613 |       9 |      120 |      -0.186 | False    | True   |
| 2024-12     |   0.47  |    0.574 |      11 |      124 |      -0.2   | False    | True   |
| 2025-01     |   0.619 |    0.599 |      12 |      124 |       0.033 | False    | True   |
| 2025-02     |   0.841 |    0.612 |       8 |      112 |       0.318 | False    | True   |
| 2025-03     |   0.442 |    0.614 |      30 |      124 |      -0.328 | False    | True   |
| 2025-04     |   0.393 |    0.622 |       8 |      120 |      -0.459 | True     | True   |
| 2025-05     |   0.549 |    0.622 |      10 |      124 |      -0.125 | True     | True   |
| 2025-06     |   0.44  |    0.636 |      28 |      120 |      -0.369 | True     | True   |
| 2025-07     |   0.48  |    0.631 |      18 |      124 |      -0.273 | True     | True   |
| 2025-08     |   0.498 |    0.638 |      20 |      124 |      -0.249 | True     | True   |
| 2025-09     |   0.253 |    0.59  |      16 |      120 |      -0.846 | True     | True   |
| 2025-10     |   0.322 |    0.56  |      10 |      124 |      -0.555 | True     | True   |
| 2025-11     |   0.455 |    0.586 |      16 |      120 |      -0.254 | True     | True   |
| 2025-12     |   0.367 |    0.558 |      10 |      124 |      -0.419 | False    | True   |
| 2026-01     |   0.706 |    0.58  |      15 |      124 |       0.196 | False    | True   |
| 2026-02     |   0.688 |    0.563 |       8 |      112 |       0.201 | False    | True   |


### Protocol selection basis: bootstrap on warm rows of each main fold (95%)

Added after the main run because the per-fold bootstrap above uses all F2 rows. Those include the F2 cold-start 27/28 trips, which the protocol excludes from the selection score (mean3_warm uses F2 warm). Same predictions, same bootstrap.

| comparison | fold | warm WRMSE cand | warm WRMSE base | 95% CI warm (cand − base) |
|---|---|---|---|---|
| B3_h56+H11 − B3_h56 | F1 | 0.1238 | 0.1238 | +0.0000..+0.0000 |
| B3_h56+H11 − B3_h56 | F3 | 0.0876 | 0.0908 | -0.0061..-0.0002 ✓ |
| B3_h56+H11 − B3_h56 | F2 | 0.0951 | 0.0981 | -0.0091..+0.0033 |
| B5_route_m10_r50+H11 − B5_route_m10_r50 | F1 | 0.1239 | 0.1239 | +0.0000..+0.0000 |
| B5_route_m10_r50+H11 − B5_route_m10_r50 | F3 | 0.0875 | 0.0892 | -0.0041..+0.0007 |
| B5_route_m10_r50+H11 − B5_route_m10_r50 | F2 | 0.0951 | 0.0998 | -0.0119..+0.0026 |
| B5_route_m10_r50+H11 − B3_h56 | F1 | 0.1239 | 0.1238 | +0.0000..+0.0001 ✗ |
| B5_route_m10_r50+H11 − B3_h56 | F3 | 0.0875 | 0.0908 | -0.0065..-0.0001 ✓ |
| B5_route_m10_r50+H11 − B3_h56 | F2 | 0.0951 | 0.0981 | -0.0091..+0.0033 |

## 3. Decision: **INCONCLUSIVE, strong positive lean. B3_h56 stays champion.**

### Against the pre-registered rule
1. **mean3_warm:** 0.1042 → **0.1022** (−0.0020). That is exactly the protocol's noise threshold (about 0.002) and the largest improvement of any challenger since Phase 1.
2. **Main folds, warm rows:**
   - F3: CI −0.0061 … −0.0002 ✓.
   - F2 warm: 0.0981 → 0.0951, CI −0.0091 … +0.0033 (spans 0).
   - F1: no change by construction, since ρ is undefined before April 2025.
   - The rule needs CI < 0 on 2 of 3 folds. **Not met.** As pre-registered, F1 being inert makes the bar "both F3 and F2", and F2's 709/710 sample (49 trips) is too small to clear it.
3. **Cold-start gate:** every CSR, CS-QZ and CS-QB score is bit-identical (ρ undefined), as pre-registered. F4: 0.1603 → 0.1593, CI −0.0037 … +0.0013.
4. **Guardrails.** Two tiny but statistically supported degradations, both from the pre-registered side effect. Correcting the 709/710 levels upward raises the network mean `glob` that every level is shrunk toward.
   - F2 core: +0.0001 … +0.0003.
   - F4 27/28: +0.0002 … +0.0016, i.e. 0.2563 → 0.2572.
   - Neither is practically material. Under the strict "no statistically supported degradation" reading they still block PROMOTE.

### Mechanism: confirmed

| 709/710 bias | B3 | B3 + H11 |
|---|---|---|
| F3 (regime target) | +0.067 | **+0.008** |
| F2 all | −0.063 | **−0.007** |
| F2 Dec–Feb (after window) | −0.099 | **+0.012** |
| F4 (after window) | −0.126 | **−0.069** |
| **test-like pooled** (F2 Dec–Feb + F4, 41 trips) | **−0.104** | **−0.004** |

- 709/710 WRMSE pooled over F3, F2 and F4: 0.2185 → 0.2048 (97.5% CI −0.029 … +0.003).
- Test-like subset: 0.2649 → 0.2441 (97.5% CI −0.053 … +0.018).
- ρ is stable across cutoffs: 0.77 (3 regime months), 0.72, 0.73, and 0.72 at the test cutoff. The monthly 709/710-to-control ratio is about 0.99 outside the window and about 0.69 inside it.
- What the CIs do and don't say. The bias removal is large and consistent in sign on every fold that can show it. The CIs are wide only because 709/710 has 8–64 trips per fold.

### Why this matters for the test
At the 2026-03-01 cutoff, 39% of B3's 709/710 level weight comes from regime months. B3 is therefore expected to under-predict 709/710 in Mar–Jun 2026 by about 10% of level: the same direction and size as the test-like bias of −0.10 above. 709/710 is about 9% of test trip weight. **H11 does not fix B5's CS-QB losses**: the truncated scenarios have no reference, as stated in the pre-registration.

### Risks
- ρ assumes the regime effect was a constant multiplier over Apr–Nov 2025, and uses 731–734 as the control. The monthly ratios inside the window range from 0.43 to 0.88.
- The glob side effect is real but tiny. A variant that keeps `glob` on the uncorrected scale would remove it. That is a new hypothesis and needs its own pre-registration; it was not tuned here.
- Promotion needs the user's decision on whether the protocol's 2-of-3 main-fold rule should be read for a feature that, by construction, can only act on 9% of trips in 2 of the 3 folds. **Changing the protocol is the user's call, not the agent's.**

## 4. Reproduce

```
cd ~/Projects/ady-datarace && uv run pytest -q -k h11     # 10 focused H11 tests
uv run pytest -q                                          # full suite: 63 tests
uv run python scripts/run_phase3_h11.py                   # ~50 s, ~140 MB; appends section 2 + 2 ledger rows
```

The pre-registration, code, tests and runner were committed in `3b71ed8` before the first H11 score.
