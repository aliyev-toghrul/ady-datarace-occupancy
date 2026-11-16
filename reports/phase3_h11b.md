# Phase 3, H11b: 709/710 regime correction with the network prior kept on the uncorrected scale (EXPLORATORY, post hoc)

## 1. Pre-registration (committed before any H11b score)

### Status: exploratory, post hoc
H11b was motivated by the H11 results we had already seen: two small significant guardrail side effects (F2 core, F4 27/28) that came from the network prior `glob` shifting. The folds are **not** untouched confirmation for it. No result here can promote a model on its own.

### Formula (calendar v2, global prior only)
H11 (`src/ady/regime.py`) is unchanged:
- ρ estimation, eligible trains (709/710), the window (2025-04-01 … 2025-11-30), the ≥ 2 regime and ≥ 2 normal month rule;
- 709/710 history levels inside the window are divided by ρ;
- predicted 709/710 rows inside the window are multiplied by ρ.

The **one** change is the network prior:

```
H11 : glob = Σ w·level_corrected / Σ w           (709/710 regime trips put on the normal scale)
H11b: glob = Σ w·level_raw       / Σ w           (exactly B3's glob, uncorrected)
L_train = (Σ w·level_corrected(train) + m_level·glob) / (W_train + m_level),   m_level = 10
```

- For every train other than 709/710, `level_corrected = level_raw`, so `S`, `W` and `glob` are identical to B3's.
- The day-of-week, holiday and profile factors don't use the levels, so they are identical too.
- **So every non-709/710 prediction is bit-identical to B3, by construction.** It is also tested.
- Unseen trains (e.g. 27/28 in F2) fall back to `glob`, which is again identical to B3.
- 709/710 rows differ from H11 only through their prior. With m = 10 against W ≈ 18–40, the change is small.

**No parameter is chosen.** It is a structural choice between the two possible scales for the prior, fixed before scoring. Its justification: the regime is a 709/710 measurement artifact under a fixed capacity, so the shrinkage target of the other trains should not depend on it.

### Cutoff safety
ρ, the levels and `glob` are computed only from `split(...)[0]`, the rows with `trip_date < cutoff`. The target-side ρ uses only the row's own `train_n` and `trip_date` and the published window. Tests: post-cutoff label poisoning, inertness where ρ is undefined (F1, every CS scenario), and D2 batch, subset, single-row, row order, shuffled labels and determinism.

### Comparisons (all on calendar v2; nothing else)
B3_h56 (reference) · B3_h56 + H11 · **B3_h56 + H11b**

Paired trip bootstrap, candidate − matching base, negative = better, 2000 resamples, seed 0:
- H11b − B3;
- H11b − H11.

The 95% CI is computed per fold (warm rows for the main folds) and per subset (709/710, core, 27/28). The primary 709/710 targets also get a 97.5% CI, the same Bonferroni convention as H11, for comparability. All results are labelled exploratory.

### Pre-stated expectations (to be checked, not tuned)
- H11b − B3 is **exactly 0** on every non-709/710 row, so F2 core, F4 27/28, CSR, every CS-QZ/CS-QB, and F1 show no change at all.
- On 709/710, H11b ≈ H11 (|Δ| ≲ 0.002 WRMSE per fold).
- mean3_warm is between H11 (0.1011) and B3 (0.1033), close to H11.
- **The promotion rule is still not expected to be met:** F1 is inert, so CI < 0 is needed on both F3 and F2 warm, and F2 has only 49 709/710 trips. Expected verdict: INCONCLUSIVE, but with the side effect removed.
