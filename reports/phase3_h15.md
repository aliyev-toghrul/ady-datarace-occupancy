# Phase 3, H15 / H5 / half-life: the March-gap sprint (calendar v2)

## 1. Pre-registration (committed before any score of these configs)

**Context.** The public LB scores are B3_h56 0.13905 and B3+H11b 0.14428. B3_h56's F1_early, the local analog of the public window, is 0.1380. Diagnostics: `scripts/diag_march_gap.py` → `logs/diag_march_gap.txt`, summarised in `docs/superpowers/AUTONOMOUS_PLAN.md`. They were run on B3_h56 only. No candidate below has been scored.

### Hypotheses and mechanisms
- **H15a (`hol_scheme="half"`):** inside a long non-working block, trips out of Baku are concentrated in the first half and trips back in the second half. One `long_mid` factor averages the two. Splitting it by relative position, rel = pos/(len−1) (h1 if rel < 0.5, else h2), recovers that asymmetry, and each `(direction, daytype)` factor captures its sign. In 2026 the split falls between 03-24 and 03-25.
- **H15b (`hol_pool=True`):** a direction with no holiday history (27/28 at test time, or a simulated new route in CS-*) currently gets a factor of 1.0, meaning no holiday effect at all. Shrinking each direction's factor toward the pooled factor for that daytype, using the same mf = 5, gives new routes the network's average holiday effect and barely moves established directions.
- **H15ab:** both. Diagnostic only, unless H15a and H15b each pass on their own.
- **H5 (`extra_level=False`):** regular trips on normal days when an extra train ran get zero weight in the level estimate. The premise is already weak (diagnostics: no suppression). **Expected: REJECT or INCONCLUSIVE.**
- **C (half_life 42, 70):** recency sweep. F-05 already found a trade-off between 28, 56 and 112. **Expected: INCONCLUSIVE.** It is tuning, so the standard rule applies with no relaxation.

### Decision rules (paired trip bootstrap, 2000 resamples, seed 0, 95% CI of candidate − B3_h56; main folds on warm rows)
- **Standard (H5, C):** protocol v3 unchanged. PROMOTE if `mean3_warm` improves, at least 2 of F1/F3/F2-warm have CI < 0 with none > 0, the CS/F4 gate holds, D2 passes, and a rerun reproduces. REJECT if `mean3_warm` is worse or any main fold has CI > 0. Otherwise INCONCLUSIVE.
- **Holiday-local (H15a, H15b), pre-registered here** because these changes touch only holiday rows and F3 has no holidays, so the standard rule cannot fire. Call it **PROMOTE-HOL** if all of:
  1. `F12_hol` (warm non-normal-daytype rows of F1 and F2, pooled): CI < 0. For H15b, a pooled CS holiday-row CI < 0 also qualifies.
  2. No main fold (F1/F3/F2 warm) has CI > 0. `F1_early` has CI not > 0.
  3. F1_core, F3_core and F2_core: none has CI > 0.
  4. No CS scenario, F4 or CSR has CI > 0.
  5. `mean3_warm` is not worse by more than 0.0005.
  6. D2 tests pass and a rerun reproduces.
  
  REJECT if any of items 2–4 fail. Otherwise INCONCLUSIVE.
- Differences in `mean3_warm` below about 0.002 are noise.

### Pre-stated expectations
- H15a: F3 is bit-identical, because it has no long blocks. Changes appear only on F1/F2 long-block rows, roughly 150 trips. The CI is likely wide. Expected verdict: INCONCLUSIVE, with a negative lean on F1_hol.
- H15b: on CS-QZ/QB-25-03 and -25-11, the holiday rows improve if the network holiday effect transfers to a new route. F1/F2 warm rows move slightly. At test time, 27/28 holiday predictions move away from the flat 1.0. Expected verdict: INCONCLUSIVE or PROMOTE-HOL.
- Nothing is uploaded. A file is built only for PROMOTE or PROMOTE-HOL.
