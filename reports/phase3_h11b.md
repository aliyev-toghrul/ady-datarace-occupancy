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

## 2. Results (EXPLORATORY, post hoc, calendar v2)

`scripts/run_phase3_h11b.py` at git `7b869e3`, 2026-11-16 20:41. Wall 32 s, peak RSS 133 MB, 4 CPUs. Deterministic rerun identical: **True**. Non-709/710 rows bit-identical to B3 on all 11 folds/scenarios: **True**.
Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI < 0, ✗ = CI > 0.

### Scores (official WRMSE)

|             |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_GQ |   CSR_all |   CSQZ_pool |   CSQB_pool |   F1_core |   F3_core |   F2_core |   F4_core |   F3_709 |   F2_709 |   F4_709 |
|:------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|----------:|------------:|------------:|----------:|----------:|----------:|----------:|---------:|---------:|---------:|
| B3_h56      |   0.1226 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1604 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0707 |    0.0629 |    0.0598 |   0.1821 |   0.2484 |   0.2369 |
| B3_h56+H11  |   0.1226 |   0.0876 |   0.1951 |    0.0932 |       0.1011 |   0.1593 |  0.2571 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0704 |    0.0631 |    0.0599 |   0.169  |   0.2341 |   0.2126 |
| B3_h56+H11b |   0.1226 |   0.0878 |   0.1912 |    0.0931 |       0.1012 |   0.1589 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0707 |    0.0629 |    0.0598 |   0.1689 |   0.2343 |   0.2134 |

### 709/710 and guardrail subsets

| subset              |   ('wrmse', 'B3_h56') |   ('wrmse', 'B3_h56+H11') |   ('wrmse', 'B3_h56+H11b') |   ('bias', 'B3_h56') |   ('bias', 'B3_h56+H11') |   ('bias', 'B3_h56+H11b') |
|:--------------------|----------------------:|--------------------------:|---------------------------:|---------------------:|-------------------------:|--------------------------:|
| F1_709              |                0.2424 |                    0.2424 |                     0.2424 |               0.1687 |                   0.1687 |                    0.1687 |
| F1_core             |                0.0906 |                    0.0906 |                     0.0906 |              -0.0116 |                  -0.0116 |                   -0.0116 |
| F2_709              |                0.2484 |                    0.2341 |                     0.2343 |              -0.061  |                  -0.0056 |                   -0.0102 |
| F2_709_after_window |                0.2734 |                    0.2526 |                     0.2526 |              -0.1013 |                   0.0091 |                    0.004  |
| F2_709_in_window    |                0.1864 |                    0.1902 |                     0.191  |               0.022  |                  -0.0359 |                   -0.0395 |
| F2_core             |                0.0629 |                    0.0631 |                     0.0629 |               0.0128 |                   0.0144 |                    0.0128 |
| F3_709              |                0.1821 |                    0.169  |                     0.1689 |               0.0673 |                   0.0087 |                    0.0064 |
| F3_709_in_window    |                0.1821 |                    0.169  |                     0.1689 |               0.0673 |                   0.0087 |                    0.0064 |
| F3_core             |                0.0707 |                    0.0704 |                     0.0707 |              -0.018  |                  -0.0168 |                   -0.018  |
| F4_27+28            |                0.2562 |                    0.2571 |                     0.2562 |               0.134  |                   0.136  |                    0.134  |
| F4_709              |                0.2369 |                    0.2126 |                     0.2134 |              -0.1277 |                  -0.0718 |                   -0.0742 |
| F4_709_after_window |                0.2369 |                    0.2126 |                     0.2134 |              -0.1277 |                  -0.0718 |                   -0.0742 |
| F4_core             |                0.0598 |                    0.0599 |                     0.0598 |               0.0094 |                   0.0101 |                    0.0094 |

### Paired trip bootstrap (95%; main folds on warm rows)

|                          | F1 warm          | F3 warm            | F2 warm          | F4                 | CSR              | CS-QZ-25-03      | CS-QZ-25-07      | CS-QZ-25-11      | CS-QB-25-03      | CS-QB-25-07      | CS-QB-25-11      | F1_709           | F1_core          | F3_709           | F3_709_in_window   | F3_core            | F2_709           | F2_709_in_window   | F2_709_after_window   | F2_core            | F4_709           | F4_709_after_window   | F4_core          | F4_27+28           | better/worse   |
|:-------------------------|:-----------------|:-------------------|:-----------------|:-------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-------------------|:-------------------|:-----------------|:-------------------|:----------------------|:-------------------|:-----------------|:----------------------|:-----------------|:-------------------|:---------------|
| B3_h56+H11b − B3_h56     | +0.0000..+0.0000 | -0.0061..+0.0002   | -0.0092..+0.0029 | -0.0039..+0.0007   | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | -0.0260..+0.0007 | -0.0260..+0.0007   | +0.0000..+0.0000   | -0.0379..+0.0121 | -0.0308..+0.0316   | -0.0510..+0.0134      | +0.0000..+0.0000   | -0.0479..+0.0105 | -0.0479..+0.0105      | +0.0000..+0.0000 | +0.0000..+0.0000   | 0/0            |
| B3_h56+H11b − B3_h56+H11 | +0.0000..+0.0000 | +0.0001..+0.0003 ✗ | -0.0004..+0.0002 | -0.0008..-0.0001 ✓ | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | +0.0000..+0.0000 | -0.0006..+0.0005 | -0.0006..+0.0005   | +0.0002..+0.0004 ✗ | -0.0012..+0.0015 | -0.0012..+0.0022   | -0.0018..+0.0015      | -0.0003..-0.0001 ✓ | -0.0007..+0.0021 | -0.0007..+0.0021      | -0.0001..+0.0000 | -0.0016..-0.0002 ✓ | 3/2            |

### 709/710 primary targets (97.5%, same convention as H11)

|                          | 709 F3+F2+F4     | 709 test-like    |
|:-------------------------|:-----------------|:-----------------|
| B3_h56+H11b − B3_h56     | -0.0292..+0.0026 | -0.0517..+0.0159 |
| B3_h56+H11b − B3_h56+H11 | -0.0007..+0.0009 | -0.0018..+0.0017 |


## 3. Decision: **INCONCLUSIVE (exploratory). B3_h56 stays champion.**

### Pre-stated expectations: all met
- **Every non-709/710 row is bit-identical to B3** on all 11 folds and scenarios. F1, F2 core, F4 core, F4 27/28, CSR, CS-QZ and CS-QB all have Δ = 0 exactly. **H11's two side effects are gone.**
- **709/710 ≈ H11:**
  - per-fold WRMSE: F3 0.1689 vs 0.1690, F2 0.2343 vs 0.2341, F4 0.2134 vs 0.2126;
  - pooled 709/710, H11b − H11 (97.5%): −0.0007 … +0.0009.
- **mean3_warm 0.1033 → 0.1012**, against 0.1011 for H11.

### Promotion rule: not met
- H11b − B3, warm rows: F1 0 (inert), **F3 −0.0061 … +0.0002**, **F2 −0.0092 … +0.0029**. No main fold has CI < 0.
- 709/710 pooled (97.5%): −0.029 … +0.003. Test-like subset: −0.052 … +0.016.

### New insight: why H11 had F3 ✓ but H11b doesn't
H11's significant F3 result was **partly the `glob` side effect on the core trains**. In the H11b − H11 comparison:
- F3 core is +0.0002 … +0.0004 ✗, so the shifted prior had slightly *helped* 731–734 in F3;
- F2 core and F4 27/28 are ✓, so it had *hurt* them there.

With the side effect removed, all that remains is the clean 709/710 effect: large bias removal, but too few trips to clear the CIs.

### Interpretation and limits
- **Mechanism:** the 709/710 regime bias is real and removed (F-30, F-31).
- **Evidence:** on the folds, its size can't be separated from noise at the protocol's bar (49–64 trips of 709/710 per fold).
- **This is post hoc.** The formula was motivated by H11's results, so these folds are not independent confirmation.
- **What would settle it:** a held-out analog, which the protocol doesn't have. The other option is a judgement call: the mechanism is documented by the organizers and the test exposure is quantified (39% regime weight at the test cutoff, F-30). That is Toghrul's decision, not a promotion.

## 4. Reproduce

```
cd ~/Projects/ady-datarace && uv run pytest -q -k h11b    # 10 focused tests
uv run pytest -q                                          # full suite: 94 tests
uv run python scripts/run_phase3_h11b.py                  # ~30 s, ~135 MB, calendar v2; appends section 2 + 1 ledger row
```
The pre-registration, code, tests and runner were committed in `7b869e3`, before the first H11b score.
