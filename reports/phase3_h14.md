# Phase 3, H14: fixed-weight B3 + residual-GBM blend with a train-age gate

## 1. Pre-registration (committed before any H14 score)

### Origin and status
An external plan (2026-11-23) proposed blending LightGBM with B3 at α = 0.4, "empirically best on F4". No blend had ever been run, so that weight had no evidence behind it, and choosing it on F4 would mean scoring on the tuning fold. H14 is the corrected version: **one fixed weight, one fixed gate, no tuning.**

Status: **confirmatory design, but informed by Phase 2.** The two components' per-fold scores (B3_h56 and G_resid, calendar v1) were already known when this was written. The weight is the uninformative 0.5. The gate was chosen because of the documented cold-start losses (CSR, F4). Read the verdict with that in mind.

### Formula
```
G   = Phase-2 G_resid: B3 + stacked residual LightGBM (default params: num_leaves 15, min_data_in_leaf 100,
      lr 0.03, early stopping on the inner 61 days, all features, target resid_b3, num_threads 2, seed 0)
age = days from the train's first trip in the history to the cutoff (0 if unseen)
p   = B3 + 0.5 · (G − B3)   if age ≥ 182 days
p   = B3                    otherwise
p   = max(p, 0)             no upper cap
```
- Halving the residual correction shrinks a noisy correction. It is not a new model.
- The gate keeps B3 wherever the GBM failed in Phase 2 (train-level cold start). On every fold and on test, any threshold between about 49 and 260 days gives the same partition. The runner reports the partition, so the exact value of 182 doesn't matter.
- Test consequence: **27/28 (~30% of test trip weight, ~7 weeks of history) stay exactly B3.** Only 731–734 and 709/710 change.
- `src/ady/blend.py`, runner `scripts/run_phase3_h14.py`, tests `tests/test_h14_blend.py`: formula, gate, cold-start rows bit-identical to B3 (F4 27/28, CS-QZ), D2 batch/subset/order/single-row, label-blind, determinism.

### Configs (calendar v2)
B3_h56 (reference) · **H14** (primary) · H14_nogate (diagnostic: same blend with no gate, not eligible) · G_resid (component, reference) · B3_h56+H11b (shown for reference only).

### Decision rule (protocol v3, unchanged)
H14 − B3_h56, paired trip bootstrap, 2000 resamples, seed 0, 95% CI, main folds on warm rows.
- **PROMOTE** only if `mean3_warm` improves, the CI is < 0 on at least 2 of F1/F3/F2-warm with none > 0, the cold-start gate holds (no significant loss on F4 or most CS-QZ), D2 tests pass, and a rerun reproduces.
- **REJECT** if `mean3_warm` gets worse, or any main fold is significantly worse.
- **INCONCLUSIVE** otherwise.
- Differences under about 0.002 in `mean3_warm` are noise.

### Pre-stated expectations (checked, not tuned)
- The gate makes the cold-start scenarios (CSR, CS-QZ, CS-QB) and the 27/28 rows identical to B3. The gate doesn't touch `mean3_warm`, because the warm rows of F1/F3/F2 are all older than 182 days.
- From the Phase 2 scores (v1): G_resid beat B3 on F1 and F3 and lost on F2-warm by about 0.012. Halving the correction should give: F1 and F3 better, F2-warm still somewhat worse, `mean3_warm` about 0.001–0.003 better.
- **Expected verdict: INCONCLUSIVE or REJECT.** F2-warm, the fold closest to test, is the likely failure. A 0.064-type gain is not a plausible outcome.
- No submission file is built unless H14 is PROMOTED or Toghrul asks. Agents never upload.

## 2. Results (calendar v2)

`scripts/run_phase3_h14.py` at git `99a0dc4`, 2026-11-23 04:14. Wall 64 s, peak RSS 338 MB, 4 CPUs, LightGBM num_threads=2. α = 0.5, MIN_AGE = 182 d.
Deterministic rerun (GBM refit) identical: **True**. Gated-out rows bit-identical to B3 on all 11 folds/scenarios: **True**. GBM's internal B3 equals the champion's predictions: **True**.
Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI < 0, ✗ = CI > 0. `G_resid` and `H14_nogate` are reference/diagnostic only. `B3_h56+H11b` is shown for reference.

### Scores (official WRMSE)

|             |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_GQ |   CSR_all |   CSQZ_pool |   CSQB_pool |   F1_core |   F3_core |   F2_core |   F4_core |   F3_709 |   F2_709 |   F4_709 |   F1_hol |   F1_norm |
|:------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|----------:|------------:|------------:|----------:|----------:|----------:|----------:|---------:|---------:|---------:|---------:|----------:|
| B3_h56      |   0.1226 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1604 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0707 |    0.0629 |    0.0598 |   0.1821 |   0.2484 |   0.2369 |   0.1498 |    0.1038 |
| B3_h56+H11b |   0.1226 |   0.0878 |   0.1912 |    0.0931 |       0.1012 |   0.1589 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0707 |    0.0629 |    0.0598 |   0.1689 |   0.2343 |   0.2134 |   0.1498 |    0.1038 |
| G_resid     |   0.124  |   0.085  |   0.187  |    0.1077 |       0.1056 |   0.1702 |  0.2808 |    0.0897 |      0.0751 |      0.301  |    0.0975 |    0.0722 |    0.0689 |    0.0589 |   0.1506 |   0.2808 |   0.1912 |   0.1491 |    0.1069 |
| H14         |   0.1222 |   0.0849 |   0.1932 |    0.098  |       0.1017 |   0.1583 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0929 |    0.0688 |    0.0617 |    0.0589 |   0.1621 |   0.2575 |   0.2079 |   0.1486 |    0.1041 |
| H14_nogate  |   0.1222 |   0.0849 |   0.1877 |    0.098  |       0.1017 |   0.1643 |  0.2679 |    0.0831 |      0.0741 |      0.2787 |    0.0929 |    0.0688 |    0.0617 |    0.0589 |   0.1621 |   0.2575 |   0.2079 |   0.1486 |    0.1041 |

### Paired trip bootstrap (95%; main folds on warm rows)

|                     | F1 warm          | F3 warm            | F2 warm            | F4                 | CSR                | CS-QZ-25-03        | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F1_core            | F3_core            | F2_core            | F1_709             | F3_709             | F2_709             | F4_709           | better/worse   |
|:--------------------|:-----------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-----------------|:---------------|
| H14 − B3_h56        | -0.0016..+0.0008 | -0.0080..-0.0039 ✓ | -0.0023..+0.0051   | -0.0047..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0000..+0.0000   | +0.0015..+0.0031 ✗ | -0.0030..-0.0009 ✓ | -0.0033..+0.0010   | -0.0107..-0.0032 ✓ | -0.0275..-0.0121 ✓ | -0.0056..+0.0220   | -0.0538..+0.0009 | 4/1            |
| H14_nogate − B3_h56 | -0.0016..+0.0008 | -0.0080..-0.0039 ✓ | -0.0023..+0.0051   | -0.0001..+0.0080   | +0.0018..+0.0033 ✗ | -0.0045..-0.0031 ✓ | -0.0038..-0.0017 ✓ | -0.0098..-0.0065 ✓ | +0.0279..+0.0372 ✗ | -0.0321..-0.0185 ✓ | +0.0119..+0.0336 ✗ | +0.0015..+0.0031 ✗ | -0.0030..-0.0009 ✓ | -0.0033..+0.0010   | -0.0107..-0.0032 ✓ | -0.0275..-0.0121 ✓ | -0.0056..+0.0220   | -0.0538..+0.0009 | 8/4            |
| G_resid − B3_h56    | -0.0009..+0.0037 | -0.0098..-0.0020 ✓ | +0.0047..+0.0175 ✗ | +0.0019..+0.0174 ✗ | +0.0080..+0.0104 ✗ | -0.0066..-0.0039 ✓ | -0.0017..+0.0017   | -0.0089..-0.0029 ✓ | +0.0596..+0.0774 ✗ | -0.0582..-0.0271 ✓ | +0.0330..+0.0717 ✗ | +0.0052..+0.0085 ✗ | -0.0006..+0.0037   | +0.0017..+0.0103 ✗ | -0.0191..-0.0046 ✓ | -0.0456..-0.0157 ✓ | +0.0068..+0.0554 ✗ | -0.1006..+0.0166 | 6/8            |

### Gate partition per fold (scored trains)

|             | gated in (blend)        | gated out (=B3)   |   max age out |   min age in |   GBM best_iter |
|:------------|:------------------------|:------------------|--------------:|-------------:|----------------:|
| F1          | 709 710 731 732 733 734 | —                 |               |          260 |              20 |
| F3          | 709 710 731 732 733 734 | —                 |               |          382 |              62 |
| F2          | 709 710 731 732 733 734 | 27 28             |             0 |          505 |              48 |
| F4          | 709 710 731 732 733 734 | 27 28             |            20 |          597 |              31 |
| CSR         | —                       | 731 732 733 734   |            48 |              |             200 |
| CS-QZ-25-03 | —                       | 731 732 733 734   |            49 |              |              20 |
| CS-QZ-25-07 | —                       | 731 732 733 734   |            49 |              |              20 |
| CS-QZ-25-11 | —                       | 731 732 733 734   |            49 |              |              20 |
| CS-QB-25-03 | —                       | 709 710           |            49 |              |             101 |
| CS-QB-25-07 | —                       | 709 710           |            45 |              |              53 |
| CS-QB-25-11 | —                       | 709 710           |            49 |              |              37 |

### Test-period exposure (aggregates only; model fitted on all history < 2026-03-01)

|         |   trip weight share | gated in   |   mean B3 |   mean H14 |
|:--------|--------------------:|:-----------|----------:|-----------:|
| 731-734 |               0.605 | True       |    0.5682 |     0.5703 |
| 709/710 |               0.093 | True       |    0.514  |     0.5168 |
| 27/28   |               0.302 | False      |    0.2346 |     0.2346 |

## 3. Verdict: INCONCLUSIVE. Not a final candidate

- **mean3_warm 0.1033 → 0.1017 (−0.0016).** That is inside the ~0.002 fold-noise band. CI < 0 only on F3-warm. F1-warm and F2-warm span 0, so the promotion rule (2 of 3) is not met. No main fold is significantly worse, so it is not a REJECT.
- **The gain sits on 709/710**, the same rows H11b already fixes: F1_709 and F3_709 are ✓, F2_709 spans 0. H11b gets there more cleanly (0.1012, with every non-709/710 row bit-identical to B3).
- **The core trains (731–734, ~60% of test trip weight) are mixed:** F1_core is **significantly worse** (+0.0015…+0.0031 ✗), F3_core better, F2_core spans 0. This is the Phase-2 G_resid core weakness, halved but still there.
- **The gate worked as designed.** Every cold-start scenario and the 27/28 rows are bit-identical to B3. Without the gate (H14_nogate), CSR, CS-QB-03 and CS-QB-11 become significantly worse. In the test, 27/28 (30%) are unchanged, and the mean prediction shifts by +0.002 (731–734) and +0.003 (709/710).
- **Expectations check:** the verdict was pre-stated as INCONCLUSIVE or REJECT. F2-warm was the expected failure, and it lost less than expected (0.0964 → 0.0980, CI spans 0). The F1-core loss was not anticipated.
- **Decision for the finals:** this changes nothing. The candidates stay B3_h56 (primary) and B3_h56 + H11b (possible second). No submission file was built for H14.
- No tuning follow-up (a different α or gate, H14 on top of H11b): any choice made after seeing these folds would be post hoc, and the expected gain is below noise.
