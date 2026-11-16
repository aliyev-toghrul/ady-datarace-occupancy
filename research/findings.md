# Validated findings

Each entry cites experiment IDs from `experiments/ledger.csv` (protocol v2, git 83b6860) or the aggregate audit `reports/data_audit.md`.

## 2026-11-15, Phase 1 baselines

**F-01. Data matches the spec exactly** (audit). 38,247 train rows / 3,353 trips and 8,014 test rows / 807 trips. No nulls or duplicates. ids rebuild from their keys. Capacity is constant per train and identical between train and test. Every test (train, station-pair) appears in train. The public window holds 38.0% of trip weight (307 trips), and the private window 62% (500 trips).

**F-02. Test composition is lopsided** (audit). 731–734 make up 488 trips (60%), Gəncə–Qəbələ 27/28 make up 244 (30%), and 709/710 make up 75 (9%). The trains with the shortest and noisiest histories carry about 40% of the score.

**F-03. Within-trip variance is 65% of the total metric-weighted variance** (audit). The Phase-0 hypothesis that trip-level error dominates was **wrong**. The segment profile matters at least as much as the trip level.

**F-04. History beats the global mean by a factor of about 2.** B0 has mean3_warm 0.290 and B1 has 0.113 (E001, E002).

**F-05. Recency helps on recent folds and hurts on F1.** B2 with half-life 28 → 112 trades F3/F2 against F1 (E004–E006). That is consistent with a level shift between the weekend-only era and spring 2025. Restricting history to daily service (B1d, E003) is worse than using all history. Weekend-era trips still carry profile information.

**F-06. The day-of-week factor is a real gain.** Removing it worsens all folds: E007 vs E005, mean3_warm 0.1151 vs 0.1088.

**F-07. The B3 level × profile × day-of-week model is the best baseline so far** (E008, mean3_warm 0.1042). Versus B1 the trip bootstrap CI is below 0 on F3 and F2 and spans 0 on F1. Versus B2_h56 it is better on F1 and F2 and slightly worse on F3. See `reports/baselines.md` for the CIs.

**F-08. The direction × daytype holiday factor is inconclusive.** E008 vs E010 differ by 0.0008 mean3_warm: it is better on F2 and worse on F1 and F1-early. With about 1.5 springs of holiday blocks, the multiplicative factor is too noisy. Don't treat holiday effects as established.

**F-09. 709/710 is the largest error source on warm folds.** WRMSE is 0.17–0.29 and bias +0.10 to +0.16 in F1/F3 (reduced-trainset regime, Apr–Nov 2025). Dropping that regime from history (E013) did not help on any fold, because the regime sits inside the validation windows themselves. The fix can't be validated with the current folds.

**F-10. Gəncə–Qəbələ (27/28) is the largest risk for test.** Weekly mean occupancy since launch was 0.16, 0.21, **0.39 (Jan 26–Feb 1, which is the school winter vacation of Jan 27–31)**, 0.22, 0.22, 0.08 and 0.06. Shrinking the train level toward the global mean causes +0.13 to +0.14 bias in F4. Lighter shrinkage (m_level=2, E011) cuts F4 from 0.160 to 0.150 and the bias to about +0.05 to +0.08, at no cost on mean3_warm (0.1047 vs 0.1042, inside the noise).

**F-11. Reproducibility.** Every baseline is deterministic, and a clean rerun reproduced all fold scores exactly. Peak RSS is about 113 MB, and the whole 13-config × 4-fold run takes about 7 s on the local CPU.

## 2026-11-16, Phase 2 (protocol v3, git 6b43532, E014–E031; details in `reports/phase2.md`)

**F-12. No challenger beats B3_h56 robustly.** It keeps the best mean3_warm (0.1042) and the best CS_pool (0.1083). Every alternative wins some folds and loses others, with significant losses on at least one main fold (paired trip bootstrap, 95% CI).

**F-13. The cold-start question is really a question about the shrinkage prior.** Lighter level shrinkage (B3_h56_ml2, E016) and B4 variants are significantly better on F4 (B4_t14/t45: CI below 0), on CSR, and on 2 of 3 CS-QZ scenarios. They are significantly worse on 2 of 3 CS-QB scenarios and on F2. CS-QB has few trips and a level near the network mean, so shrinking toward the global mean helps there. Gəncə–Qəbələ is about 0.2 against a network mean of about 0.6, which is exactly where that shrinkage hurts. The evidence closest to the test situation (F4 plus CS-QZ, with about 50 trips per train) favours light shrinkage for 27/28. It's a route-specific result, not a global improvement.

**F-14. The horizon-dependent level blend (B4, τ = 14/45/120) is not a general improvement.** It helps F4, the 1-month window, and hurts F1 and F2 (CI > 0). A longer τ, which trusts recent weeks for longer, steadily worsens F1. Rejected as a global rule.

**F-15. The pooled month-of-year index hurts** (E022, 7 folds significantly worse). With 1–2 years per calendar month it absorbs trend, not seasonality. The GBM shows the same effect: `month` is its second most important feature, and the GBM underpredicts the core trains by −0.03 to −0.04.

**F-16. Stacked LightGBM** (2 threads, deterministic, early stopping on an inner 61-day holdout; 15–38 s per config, peak 292 MB):
- **Raw target fails cold start**: G_y is +0.09 to +0.15 worse on CS-QZ.
- **The residual-on-B3 target** improves F3 (CI below 0) and the 709/710 regime folds. It is **worse on the core 731–734** in F1 and F2 (0.099 vs 0.091 and 0.070 vs 0.063) and on F4 and CSR.
- Early stopping often lands on the 20-iteration floor, so the residual signal beyond B3 is weak.
- Dropping `month` flips the fold pattern (5 better, 5 worse): unstable. Not promoted.

**F-17. Calendar features help inside the GBM (H3 supported in that form).** With the calendar removed, G_resid goes F1 0.1215 → 0.1445, F1 holiday days 0.139 → 0.185, F1 ordinary days 0.114 → 0.127, and CS_pool 0.111 → 0.124. G_y and the num_leaves=31 pair show the same direction. The **multiplicative direction × daytype factor in B3/B4 stays inconclusive**: it helps F2 holiday days (0.167 vs 0.190) and hurts F1 holiday days (0.158 vs 0.146).

**F-18. Holiday days are harder.** For B3, F1 holiday days score 0.149 against 0.113 for ordinary days. No model fixes this robustly. The 11-day block in March 2026 has no historical analog.

**F-19. Audit catch.** The first GBM feature `seg_frac` used a minimum over the predicted batch, which is cross-row and violates D2. It was numerically inert, because every window contains trips that start at segment 1, and all scores were identical after the fix. It is now strictly row-local, and `test_gbm_features_single_row_matches_batch` fails on the old code.
