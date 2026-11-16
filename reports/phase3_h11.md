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
