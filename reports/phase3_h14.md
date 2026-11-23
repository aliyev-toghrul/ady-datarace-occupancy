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
