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

## 2026-11-16, Phase 3 exp 1: route-aware level prior (protocol v3, git 4c21371, E032–E040; details in `reports/phase3_exp1.md`)

**F-20. A route-aware level prior removes most of the 27/28 level bias but is not promotable.** The two-step pull train → route → network (B5) cuts the F4 bias on 27/28 from +0.134 to +0.035 … +0.093. WRMSE on 27/28 falls from 0.256 to 0.232 … 0.241. Only the mildest variant (m_level 10, m_route 50) has CI < 0 on F4. Every variant is significantly worse on F2-warm and on CS-QB-25-03 and -25-11. The core 731–734 are unchanged to within 0.001. mean3_warm never improves (best 0.1043). This is the F-13 trade-off again: a better target for the pull does not escape it.

**F-21. History-calibrated shrinkage contradicts F4.** Backtesting "young" 49-day windows on pre-cutoff history selects strong reversion to the network mean (m = 20–200) at every cutoff. B5_glob_bt is worse on F4 by +0.004 to +0.020 (CI) and on CS-QZ. No route in history resembles Gəncə–Qəbələ's level of about 0.2, so how much to shrink 27/28 cannot be validated. It is a structural assumption, and F4 (1 month) is the only direct evidence.

**F-22. The dominant 27/28 error is day-of-week contrast, not level.** In F4, 27/28 error is entirely trip-level. After the route prior, bias² is 0.0012 of an MSE of 0.054. Actual occupancy is 0.05–0.10 on weekdays against 0.35–0.51 at weekends, and history shows the same shape (0.10–0.15 vs 0.51–0.55). The prediction compresses it to 0.16–0.18 vs 0.28–0.32, because the per-train day-of-week factor (6 trips per day, shrunk toward 1 with mf = 5) flattens a 4–5× ratio to about 1.8×. → H12.

**F-23. Reproducibility and leakage.** B5 with the network prior and m = 10 reproduces B3 bit for bit on all four folds (test). The batch, subset, single-row and scrambled-label checks pass for 5 B5 configs. A rerun of the primary was identical. The run takes about 30 s at 125 MB peak.

## 2026-11-16, Phase 3 exp 2: route-pooled day-of-week factor H12 (protocol v3, git 83b38e0, E041–E042; details in `reports/phase3_exp2.md`)

**F-24. H12 on its own is not an improvement.** *(Isolation claim corrected by F-35.)* B3 + H12: F4 on 27/28 goes from 0.256 to 0.250 (CI spans 0). CS-QZ-25-11 is significantly worse, and pooled CS-QZ is worse even with a Bonferroni-adjusted CI. Main folds, core trains and every 709/710 and CS-QB score are unchanged, so the daily-service rule isolates the change as intended. mean3_warm is 0.1043.

**F-25.** *(Attribution corrected by F-35.)* **Combined with the light route prior, it gives the first significant 27/28 gain, but not a promotable model.** B5_route_m10_r50 + H12 takes F4 on 27/28 from 0.256 to 0.229 and F4 from 0.160 to 0.147. Both CIs stay below 0 after Bonferroni adjustment over 3 pre-specified challengers. It keeps all of B5's guardrail losses (F2-warm and CS-QB-25-03 and -25-11 worse). The gain needs both parts: the level must come down and the weekday/weekend contrast must widen.

**F-26. 27/28 have direction-specific weekend peaks.** *(Its use as the explanation of the F4 Saturday loss is corrected by F-35.)* Ratios to the monthly mean:
- 27 (Gəncə→Qəbələ): Sat 2.96, Sun 2.02.
- 28 (return): Sat 1.82, Sun 2.56.

So the pattern is out on Saturday, back on Sunday. Pooling across directions widens the weekday/weekend contrast (Sun/weekday factor ratio 1.6 → 2.6; weekday bias +0.18 → +0.14) but blurs Saturday versus Sunday (Saturday bias +0.11 → +0.26). Even the established Qazax trains have train-specific weekday shapes (733 vs 731), which is why route pooling slightly hurts CS-QZ.

## 2026-11-16, Phase 3 H13: direction-preserving weekday/weekend pooling (protocol v3, pre-registered in `9950d83`, E043–E044; details in `reports/phase3_h13.md`)

**F-27. H13 is rejected.** The pooled weekday/weekend contrast was combined with each train's own day split, with B3's mf = 5 and H12's daily-service rule. F4 on 27+28: 0.273 vs 0.256 for B3 (CI −0.040 … +0.072). Combined with B5_r50: 0.2411, the same as B5_r50. mean3_warm, core trains, F1/F3/F2 and CS-QB are unchanged. CS-QZ is unharmed, an improvement over H12. The pre-registered mechanism failed: the Saturday bias rose to +0.36 (H12: +0.26, B3: +0.11).

**F-28. With the level biased high, the multiplicative model cannot use a correct weekday/weekend contrast.** H13 restores most of 27's contrast (Sat/weekday factor ratio 4.6 vs 2.2 under B3; raw 6.2) and halves the weekday MSE (0.037 → 0.018). But the over-estimated 27/28 level (F-20, F-21) times a large weekend multiplier overshoots the weekend (predicted about 0.71 vs actual 0.35 and 0.51). The day-of-week shape and the level are not separable improvements for 27/28: a fix to one exposes the error in the other.

**F-29. With 2–3 trips per day, B3's mf = 5 erases a train's own Sat/Sun split.** Under H13, 27's Sat/Sun ratio is 1.13 (raw 1.47) and 28's is 0.89 (raw 0.71). F4's weekend error on 27/28 is mostly variance (var_resid 0.12–0.15 of a 0.18–0.25 MSE) across 4 Saturdays and 4 Sundays per train. Day-split effects on this route can't be validated with the available folds.

## 2026-11-16, Phase 3 H11: 709/710 reduced-trainset regime (protocol v3, pre-registered in `3b71ed8`, E045–E046; details in `reports/phase3_h11.md`)

**F-30. The 709/710 regime is a stable, estimable multiplier.** Against the 731–734 control, the monthly 709/710 level ratio is about 0.99 outside Apr–Nov 2025 and about 0.69 inside it. Estimated ρ from pre-cutoff history: 0.77 (F3), 0.72 (F2), 0.73 (F4), 0.72 (test cutoff). At the test cutoff, 39% of B3's 709/710 level weight lies in regime months, so B3 should under-predict 709/710 in the test by about 10% of level.

**F-31. H11 removes the 709/710 regime bias and gives the best mean3_warm so far, but does not meet the promotion rule.**
- Bias: F3 +0.067 → +0.008; F2 −0.063 → −0.007; test-like subset (after the window, with regime history) −0.104 → −0.004.
- mean3_warm 0.1042 → 0.1022.
- F3 CI < 0; F2-warm CI spans 0 (−0.0091 … +0.0033); F1 cannot change.
- The glob side effect gives tiny significant degradations: F2 core +0.0002, F4 27/28 +0.0009.
- Verdict: INCONCLUSIVE with a strong positive lean.

**F-32. H11 cannot affect any cold-start scenario.** CS-QB/CS-QZ truncation removes either the regime or the normal reference, so ρ is undefined and every CS score is bit-identical. The idea that H11 would unblock B5's CS-QB losses is refuted by construction. Those losses come from short weekend windows, not from the regime.

## 2026-11-16, calendar v2 (final audit A-1; pre-registered in `d93ea87`; ledger rows `*_calv2`; details in `reports/calendar_v2.md`)

**F-33. Calendar v1 missed 12 official non-working days and one working-day override. Fixing them helps slightly and consistently, and changes no verdict.**
- **What v1 missed** (all verified against the original sosial.gov.az pages, pre-cutoff): 20 January in every year, eight five-day-week rest days, two election days, and the 2024-01-07 working Sunday.
- **Champion B3_h56, v1 → v2:** mean3_warm 0.1042 → 0.1033; F2 holiday days 0.155 → 0.148. Per-fold CIs span 0.
- **Control.** B3 without the holiday factor is bit-identical between versions, so the change is the calendar's.
- **Same-calendar re-tests reproduce the v1 verdicts:**
  - H11: 0.1033 → 0.1011, INCONCLUSIVE with a strong positive lean;
  - B5r50 + H12: 27/28 gain significant, F2-warm and CS-QB losses remain.
- **Test exposure.** Two corrected blocks fall in the test windows (7–9 March, 9–11 May 2026): 80 of 807 test trips (24 of them 27/28) are on changed dates.

## 2026-11-16, H11b (EXPLORATORY, post hoc; calendar v2; pre-registered in `7b869e3`; details in `reports/phase3_h11b.md`)

**F-34. Keeping the network prior on the uncorrected scale removes H11's side effects, and also its F3 significance.**
- H11b corrects only 709/710's own level. Every other prediction is bit-identical to B3 (tested, and verified on all 11 folds and scenarios). mean3_warm 0.1033 → 0.1012 (H11: 0.1011).
- No main fold has CI < 0: F3 warm −0.0061 … +0.0002, F2 warm −0.0092 … +0.0029.
- **H11's F3 ✓ was partly the shifted `glob` helping the core trains in F3** (H11b − H11 F3 core: +0.0002 … +0.0004).
- The clean 709/710 effect is a large bias removal on 49–64 trips per fold, which the protocol's per-fold CIs can't resolve.
- Exploratory: the formula was motivated by H11's results.

## 2026-11-20, H12 review corrections (Codex review C2C-001; RETROSPECTIVE; details in `reports/phase3_exp2_review.md`)

**F-35. H12 was a coupled recalibration. Its gain over B5 isn't established, and its Saturday loss is level amplification, not direction averaging.**
- **Coupling.** Swapping the day-of-week table re-estimates the holiday factor, trip levels, `glob` and all train levels (`route_prior._trip_levels`). Pooling covers all daily-service trains (including 731–734), not only 27/28. Non-pooled predictions move by ≤ 1.7e-5. F-24's "isolates the change as intended" holds for the factor table only.
- **Attribution.** On v2, B5+H12 − B5 F4 27/28 is −0.040…+0.020 (97.5%). F-25's "the gain needs both parts" is not established; the significant part is B5's.
- **Mechanism (descriptive; 4 weekend trips per cell).** H12's Saturday bias rises for both 27 (+0.13 → +0.27) and 28 (+0.10 → +0.25). The weekday bias (+0.12…+0.20 vs actual 0.07) shows a too-high level that larger weekend factors multiply. This is the F-28 mechanism (found in H13), now shown to explain H12's Saturday loss too.
- **v2 B3+H12** (E053, exploratory): mean3_warm 0.1033, F4 27/28 0.2498 (CI spans 0), CS-QZ pooled worse. Not promoted.

**F-36. A fixed 0.5 blend of B3 with the residual GBM (H14, age-gated to spare cold-start trains) is INCONCLUSIVE: mean3_warm 0.1033 → 0.1017, inside noise.**
- CI < 0 only on F3-warm. The gain is concentrated on 709/710, where it overlaps with H11b. F1 core (731–734) is significantly worse (+0.0015…+0.0031).
- The train-age gate (≥ 182 d) keeps 27/28, CSR and every CS scenario bit-identical to B3. The ungated blend loses significantly on CSR and CS-QB-03/11, confirming that the GBM's cold-start weakness persists at α = 0.5.
- E054–E056, `reports/phase3_h14.md`. Origin: an external plan's "α = 0.4 best on F4" was unsupported. α was fixed at 0.5 with no tuning.

## 2026-11-23, March-gap sprint (H15a/H15b/H5/half-life; protocol v3, calendar v2; pre-registered in `6915e62`; E057–E062; details in `reports/phase3_h15.md`)

**F-37. The public LB matches local F1_early.** B3_h56 scores 0.1381 on F1_early (2025-03-01…04-15) and 0.13905 on the public LB. The jump from mean3_warm (0.103) is caused by the window: early spring, the Novruz block, and 709/710 and 27/28 errors. It is not a validation failure. The public window puts 25.7% of its trip weight on `long_mid` days. In F1, most of the holiday error is 709/710 over-prediction (+0.14…+0.28 bias), not core.

**F-38. Splitting `long_mid` into exodus and return halves (H15a) shows no significant effect.** The point estimates lean favourable (F1_early 0.1381 → 0.1360), but F12_hol's CI is −0.0054…+0.0039, and the test-time effect on 731–734 is ≤ 0.002. REJECT by the letter of the rule. The direction asymmetry seen in Novruz 2025 is too thin (1–2 blocks per year) to estimate.

**F-39. The network-average holiday effect does not transfer to a new route (H15b).** Pooling holiday factors so that directions without history get the network effect is significantly worse on CS_hol (+0.0014…+0.0081), CSR and F1 warm. So 27/28 keep a flat holiday factor of 1.0, and no validated alternative exists before the cutoff.

**F-40. Extra trains do not visibly suppress regular trains (H5 premise).** On normal days, 731–734's dow-adjusted ratio is about 1.00 with or without an extra train. Zeroing extra-day trips in the level estimate (H5) gains on 709/710 only as a side effect, by dropping most of the Sep–Dec 2025 regime history. Core gets significantly worse on all three folds. Not eligible.

**F-41. Half-life 56 is a local optimum.** 42 is worse on F1 warm and 70 is worse on F3 warm (both significant, about 0.0003). Consistent with F-05.

**F-42. Weekend-era holiday trips should stay in the holiday factors (H16, post hoc).** Estimating the factors from the daily era only is significantly worse on F3 warm, F2 warm and F2_hol. mean3_warm 0.1043. REJECT.

**F-43. Young daily trains need their own level and their own day-of-week contrast together (H17b); either one alone fails.** H17b is gated to young (≤ 120 d) daily-service trains, which at test means 27/28 only, with ml = 0 plus mf = 1.
- **Result:** F4 27/28 0.2562 → 0.2131 (trip-bootstrap 97.5% CI −.0705..−.0224; date-clustered −.0784..−.0200).
- **Cold start:** CSR and CSQZ_pool improve. No CS-QZ scenario is significantly worse (CS-QZ-25-03 +.0013, n.s.). F1/F3/F2/CS-QB are bit-identical.
- **H17a (level only):** n.s. on F4 and significantly worse on CS-QZ-25-03. The lower level drags the weekends down (F-28).
- **At test time:** 27/28 weekday 0.158 → 0.097; weekend unchanged (0.42).
- **Status:** slot-2 candidate; promotion is impossible by construction. E064–E065, `reports/phase3_h17.md`.

### 2026-11-23 evening, CDO diagnostic

**F-44. Qəbələ-bound demand is seasonal, and both Qəbələ routes move together.**
- The late-February 2026 drop in 27/28 (weekly trip mean 0.22 → 0.06, capacity constant at 123) coincides with a drop in 709/710 (0.85–0.94 → 0.33–0.54). Core trains are flat.
- 709/710 in 2024 (pre-regime): Jan .60, Feb .49, Mar .40 (trough), May .64, Jun–Aug .72–.78. 2025 has the same March trough.
- So the late-Feb drop is the onset of a spring trough, not a persistent level. A short half-life for young trains (H18) is rejected on mechanism without a run.
- It is consistent with H11b losing on the public (Mar–Apr) window.
- A Qəbələ seasonal ratio (H19) can't be validated before the deadline: no prior year for 2024, the 2025 regime confound, and no 27/28 seasonal history.
- Descriptive; CDO diagnostic 2026-11-23.

## 2026-11-26 Sprint v4 (overnight)

Branch `exp/v4-gbdt`; calendar v2; details in `reports/v4_t004.md`, `reports/v4_t005.md`.

**F-45.** GBDT v2 level residual over B3+H17b (rich segment/calendar/momentum features, age-gated ≥ 120 d), both L2 and xentropy-logit: mean3_warm 0.1060 / 0.1100 vs 0.1033. F3_warm significantly better, F1_warm and F2_warm significantly worse. The residual level signal doesn't transfer across folds (inner early stopping finds 1–9 iterations on F1). Peak under-prediction isn't fixed (F2 peak bias −.089 → −.118). REJECT (E066, E067).

**F-46.** A learned segment-profile model (trip level fixed at B3+H17b, core-only, LightGBM residual on profile or Ridge, no time-identifier features): mean3_warm 0.1027 / 0.1029 vs 0.1033. F1/F3 core significantly better, F2 core significantly worse (P5a +.0017..+.0048, P5b +.0096..+.0116). The un-normalised profile leaks a +1…+10% level shift. REJECT (E068, E069).

Builder note on F-46: the test ratio prediction/H17b on core ranges 0.99-1.04 (P5a, per train x nonwork; some cells below 1) and 1.06-1.10 (P5b).

**F-47 (pattern, not a test).** Three learned-correction families now share one signature: **they help on F1/F3 (2025) and hurt on F2 (Nov 2025–Feb 2026), the fold closest to test.** B3's local, decayed estimates adapt to the newest regime, while stacked-window learners average over older regimes. Any future learner needs a mechanism for regime recency *before* it can be credible. I have no ex-ante hypothesis for that tonight that doesn't come from these scores.

Builder correction to F-47: the "help on F1/F3, hurt on F2" signature holds for F-46 only in this form. In F-45, F1_warm was also significantly WORSE (only F3 improved). F-16 recorded an F3 improvement with worse core on F1, F2 and F4, plus CSR. The common part across the three is: an F3 gain and F2 core damage.

**F-48 (Phase 0 facts; B3_h56+H17b, calendar v2).**
- (a) The saturation premise is false: rows with pred > 0.90 are 2.7% of F1 rows and 1.1% of its SE, 0% in F3/F4, 0.1% in F2. Peaks are under-predicted: rows with y > 0.85 have bias -0.037 (F1), -0.042 (F3), -0.089 (F2), -0.143 (F4) and carry 6% / 10% / 16% / 49% of SE.
- (b) In-fold ORACLE bias removal by train x month x weekend plus segment (cheating bounds, not models) gives F1 .0819, F3 .0565, F2 .1020, F4 .1268 against base .1226 / .0908 / .1926 / .1389. CDO reading: an honest 0.060 public score isn't reachable with the B3 family on our analogs.

## 2026-11-26 Sprint v5

Branch `exp/v5-sprint`; calendar v2; details in `reports/v5_t007.md` to `reports/v5_t011.md`. F-49 to F-54 are verbatim from the CDO evaluations.

**F-49.** Recency weighting (hl 90) + matched population + no floor doesn't rescue level-residual learners: A1/A2/A4 mean3_warm .1047/.1044/.1137 vs .1033. Early stopping doesn't transfer across cutoffs (F2 asks for 800–2200 trees, test asks for 1). On test, A1/A2 reduce to a single-tree intercept, i.e. the recency-weighted mean training residual (−.012). **The level residual over B3 has no transferable structure beyond a drifting intercept.** (E070–E074)

Builder note on F-49: A1/A2 reduce to one tree per seed on test; on other folds early stopping picked up to a few thousand trees (E070-E074).

**F-50 (Builder observation, design-relevant).** B3+H17b over-predicts recent training windows by 1.2–4 pts on average, but under-predicts peak trips (F2: 13 warm peak trips, bias −.37). An intercept fix and a peak fix pull in opposite directions.

**F-51.** With the level held exactly at B3+H17b, a recency-weighted learned segment shape is worth ≤ .0003 in mean3_warm, and only F2 is significant (B1). P5a's F1/F3 core gains (F-46) were mostly the leaked level shift. **The core segment profile is not a usable lever beyond B3's shrunk profile.** (E075–E077)

Builder note on F-51: "P5a's gains were mostly the leaked level shift" is consistent with B1 but not isolated: B1 also changed the recency weights and the early-stopping window, and P5a with normalisation only was not run.

**F-52.** A robust location (weighted median/Huber) for young daily trains helps simulated-route cold starts (CS-QZ) but hurts the real launch (CSR) and does nothing on F4. No net evidence. (E078, E079)

**F-53.** The Qəbələ route has a recurring month-of-year season (winter high, March trough, summer high; Feb→Mar fell in 2024 and 2025). A hist-only, regime-excluded season factor on 709/710 cuts F1_early .1381 → .1181 and mean3_warm .1033 → .1020. Its private-horizon effect is untestable (the 2025 Apr–Nov regime confound). (E080, E081)

**F-54.** 733's error is a seasonal level drift (≈ ±.025) plus day noise. There's no stable dow structure. Removing the drift entirely would gain ≈ .003 on 733 alone (≈ 15% of core weight), and a core season index is already in the graveyard (B4_t45_season). Not worth a task.

Builder note on F-54: CDO diagnostic from EVAL-009; the Builder did not re-run it.

**F-55.** D1 = H17b + Qəbələ season (S709) is SLOT2 under the V5 Tier-2 bar: mean3_warm .1020, F1_early .1181 (99% CI < 0). CSV sha 9d917301…. The private-window effect (709/710 up in May–Jun) rests on the 2024 analog only.

Note under F-55 (EVAL-011): 46 D1 test predictions exceed 1, all on 731–734 and identical in H17b; train core labels never exceed 1. No cap applied (it would be a post-hoc rule).

Builder note on F-55: D1 failed the stricter TASK-009 rule (F2_709 CI spans 0), F1 709/710 April–June 2025 is significantly worse (.2076 → .2598) and F1_late is worse in point (.1117 → .1262).
