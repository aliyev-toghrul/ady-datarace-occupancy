# Phase 3, H17: young daily trains use their own level and own dow contrast (calendar v2)

Sprint task TASK-001 (CDO, 2026-11-23). Builder: Claude Code. Branch `exp/s-001-h17-young` from `exp/autonomous-march` (`a89f39c`).

## 1. Pre-registration (committed before any H17 score)

**Bar: slot 2 only.** For F1/F3/F2 the gate selects no scored train, so those predictions are bit-identical to B3 by construction. mean3_warm cannot change, and promotion is impossible.

### Hypothesis and mechanism
B3 shrinks each train's level toward `glob` (ml = 10) and each dow factor toward 1 (mf = 5). Both assume that a young train behaves like the network. Gəncə–Qəbələ (27/28) does not: its level is ≈0.2 vs ≈0.6 (F-21), and its weekend/weekday contrast is 4–5× (F-22). By F-28, level and contrast are not separable. H12/H13 fixed the contrast with a level that was too high and overshot weekends. B5 fixed the level and kept the compressed contrast. **H17 fixes both together, and only for young daily-service trains.** The gate excludes 709/710 (weekend trains), which is the known failure of global ml2/B5 (F2-warm, CS-QB).

### Gate (fixed, history only)
`young_daily(train) = train ∈ daily_trains(t)` (`ady.dow_pool.daily_trains`, DAILY_BALANCE 0.5) **and** `(cutoff − first trip_date of that train in hist).days ≤ 120`. Code: `src/ady/young.py`.
Expected membership: test cutoff and F4 → {27, 28}; CSR → {731–734} (plus any unscored extras); CS-QZ-* → the truncated Qazax daily trains; F1/F3/F2 and CS-QB-* → no scored train. The runner asserts and reports membership per fold.

### Configs (exactly two, co-primary, Bonferroni k = 2 → 97.5% CIs)
- **H17a** `{"half_life": 56, "young_ml": 0}`: gated trains use their own decayed mean level (no pull toward glob). mf unchanged.
- **H17b** `{"half_life": 56, "young_ml": 0, "young_mf": 1}`: H17a, plus the gated trains' own dow factor uses mf = 1.
- Non-gated trains: B3 exactly.

**Implementation of "glob from B3's fd" (H17b).** B3's holiday factor `fh` (direction × daytype) is computed from `r2 = r / fd` over all trips. It therefore depends on fd too, not only through glob. To keep non-gated trains bit-identical, **both `glob` and `fh` are computed from B3's fd (mf = 5) exactly as in the champion.** The young fd (mf = 1) enters only (i) the gated trains' own trip levels, as `level · fd_B3 / fd_young` = `tmean / (fd_young · fh)`, and (ii) the dow lookup for the gated trains' rows. Segment profile, hl = 56 and holiday factors are unchanged.

### Measurements
B3_h56, H17a, H17b, and Δ vs B3 with a paired trip-bootstrap 97.5% CI (2000 resamples, seed 0):
- **Main folds:** F1/F3/F2 warm (expected Δ = 0 exactly), mean3_warm, F1_early/late, and core per fold.
- **F4:** F4_all, **F4_GQ (27/28)**, F4_GQ_bias, and the F4_GQ weekday/Sat/Sun bias (descriptive).
- **Cold start:** CSR_all, CSR_late, CS-QZ-25-03/07/11 `_all` and `_late`, CSQZ_pool, and CSQB_pool (expected bit-identical).
- **709/710 subset**, plus the paired H17b − H17a CI on F4_GQ.
- **Test exposure** (no labels):
  - 27/28 mean prediction, weekday/weekend × public/private window;
  - the trip-weighted (1/n_segments) RMS difference vs B3 over all test rows;
  - the Pearson correlation of the test prediction vector with B3;
  - the share of trip weight changed.

### Verdict rule (fixed, copied from TASK-001)
For each config:
- **SLOT2_CANDIDATE** iff all four hold:
  1. the F4_GQ Δ CI (97.5%) lies entirely below 0;
  2. none of CS-QZ-25-03/07/11 (all), CSQZ_pool or CSR_all has a CI entirely above 0;
  3. F1/F3/F2 and CS-QB are bit-identical to B3, and the tests plus D2 pass;
  4. a clean rerun reproduces the numbers.
- **REJECT** (mechanism) if F4_GQ's CI is not below 0, or if any CS-QZ/CSR CI is entirely above 0.
- **REVISE** if bit-identity, the gate or D2 fail (implementation).
- **Choosing between them:** if both qualify, pick **H17b** only if the paired H17b − H17a F4_GQ 97.5% CI lies below 0; otherwise pick H17a. No other selection criterion.
- **Caveat:** B5, H12 and H13 have already used F4 (≈112 trips of 27/28, 1 month, no late horizon). The F4 result is evidence for slot 2, not proof. CS-QZ_late and CSR_late are the private-horizon proxies for young daily trains.

### Run discipline
One run of `scripts/run_phase3_h17.py` under `/usr/bin/time -v`. No grids and no extra configs. Abort if RSS > 1 GB, wall > 5 min, or any non-gated prediction differs from B3. Ledger rows E064 (H17a) and E065 (H17b).

## 2. Results (calendar v2)

`scripts/run_phase3_h17.py` at git `7e705aa`, 2026-11-23 19:18. Wall 29 s, peak RSS 197 MB, 4 CPUs.
B3_h56 here equals the champion: **True**. Deterministic in-process rerun identical: **True**. Non-gated rows bit-identical to B3 on every fold (asserted; the run aborts otherwise): **True**.

### Gate membership per fold (all gated trains; scored ∩ gated)

|             | gated                | scored∩gated         |
|:------------|:---------------------|:---------------------|
| F1          | []                   | []                   |
| F3          | []                   | []                   |
| F2          | []                   | []                   |
| F4          | [27, 28]             | [27, 28]             |
| CSR         | [731, 732, 733, 734] | [731, 732, 733, 734] |
| CS-QZ-25-03 | [731, 732, 733, 734] | [731, 732, 733, 734] |
| CS-QZ-25-07 | [731, 732, 733, 734] | [731, 732, 733, 734] |
| CS-QZ-25-11 | [731, 732, 733, 734] | [731, 732, 733, 734] |
| CS-QB-25-03 | []                   | []                   |
| CS-QB-25-07 | []                   | []                   |
| CS-QB-25-11 | []                   | []                   |
| test        | [27, 28]             | [27, 28]             |

### Fold bit-identity to B3 (whole fold)

|             |   H17a |   H17b |
|:------------|-------:|-------:|
| F1          |      1 |      1 |
| F3          |      1 |      1 |
| F2          |      1 |      1 |
| F4          |      0 |      0 |
| CSR         |      0 |      0 |
| CS-QZ-25-03 |      0 |      0 |
| CS-QZ-25-07 |      0 |      0 |
| CS-QZ-25-11 |      0 |      0 |
| CS-QB-25-03 |      1 |      1 |
| CS-QB-25-07 |      1 |      1 |
| CS-QB-25-11 |      1 |      1 |

### Scores (official WRMSE; bias = mean(pred − actual), 1/n_segments weights)

|                  |   B3_h56 |    H17a |    H17b |
|:-----------------|---------:|--------:|--------:|
| mean3_warm       |   0.1033 |  0.1033 |  0.1033 |
| F1_warm          |   0.1226 |  0.1226 |  0.1226 |
| F3_warm          |   0.0908 |  0.0908 |  0.0908 |
| F2_warm          |   0.0964 |  0.0964 |  0.0964 |
| F1_early         |   0.1381 |  0.1381 |  0.1381 |
| F1_late          |   0.1117 |  0.1117 |  0.1117 |
| F1_core          |   0.0906 |  0.0906 |  0.0906 |
| F3_core          |   0.0707 |  0.0707 |  0.0707 |
| F2_core          |   0.0629 |  0.0629 |  0.0629 |
| F4_core          |   0.0598 |  0.0598 |  0.0598 |
| F4_all           |   0.1604 |  0.1483 |  0.1389 |
| F4_GQ            |   0.2562 |  0.2323 |  0.2131 |
| F4_GQ_bias       |   0.134  |  0.0343 |  0.0431 |
| F4_GQ_bias_wkday |   0.1845 |  0.1019 |  0.0694 |
| F4_GQ_bias_sat   |   0.1125 | -0.0362 |  0.0802 |
| F4_GQ_bias_sun   |  -0.0966 | -0.2328 | -0.1258 |
| CSR_all          |   0.0805 |  0.0789 |  0.0789 |
| CSR_late         |   0.0972 |  0.095  |  0.0948 |
| CS-QZ-25-03_all  |   0.0923 |  0.0933 |  0.0936 |
| CS-QZ-25-03_late |   0.098  |  0.0993 |  0.0998 |
| CS-QZ-25-07_all  |   0.0689 |  0.0681 |  0.0677 |
| CS-QZ-25-07_late |   0.0754 |  0.0763 |  0.0749 |
| CS-QZ-25-11_all  |   0.0736 |  0.0658 |  0.069  |
| CS-QZ-25-11_late |   0.0766 |  0.0693 |  0.0729 |
| CSQZ_pool        |   0.0789 |  0.0768 |  0.0777 |
| CSQB_pool        |   0.2633 |  0.2633 |  0.2633 |
| F1_709           |   0.2424 |  0.2424 |  0.2424 |
| F2_709           |   0.2484 |  0.2484 |  0.2484 |
| F4_709           |   0.2369 |  0.2369 |  0.2369 |

### Paired trip bootstrap, 97.5% CI of WRMSE(candidate) − WRMSE(ref), 2000 resamples, seed 0 (✓ CI < 0, ✗ CI > 0)

|                  | H17a − B3_h56      | H17b − B3_h56      | H17b − H17a      |
|:-----------------|:-------------------|:-------------------|:-----------------|
| F1_warm          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F3_warm          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F2_warm          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F4_all           | -0.0361..+0.0077   | -0.0344..-0.0108 ✓ | nan              |
| F4_GQ            | -0.0756..+0.0141   | -0.0705..-0.0224 ✓ | -0.0438..+0.0139 |
| CSR_all          | -0.0018..-0.0013 ✓ | -0.0020..-0.0011 ✓ | nan              |
| CSR_late         | -0.0025..-0.0020 ✓ | -0.0029..-0.0019 ✓ | nan              |
| CS-QZ-25-03_all  | +0.0002..+0.0018 ✗ | -0.0003..+0.0030   | nan              |
| CS-QZ-25-03_late | +0.0005..+0.0021 ✗ | -0.0001..+0.0037   | nan              |
| CS-QZ-25-07_all  | -0.0014..-0.0001 ✓ | -0.0020..-0.0004 ✓ | nan              |
| CS-QZ-25-07_late | +0.0001..+0.0015 ✗ | -0.0015..+0.0005   | nan              |
| CS-QZ-25-11_all  | -0.0096..-0.0059 ✓ | -0.0073..-0.0023 ✓ | nan              |
| CS-QZ-25-11_late | -0.0096..-0.0045 ✓ | -0.0070..-0.0007 ✓ | nan              |
| CSQZ_pool        | -0.0027..-0.0015 ✓ | -0.0022..-0.0003 ✓ | nan              |
| CSQB_pool        | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F1_core          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F3_core          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F2_core          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F4_core          | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F1_709           | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F2_709           | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |
| F4_709           | +0.0000..+0.0000   | +0.0000..+0.0000   | nan              |

### Test exposure (no labels; fit on all history < 2026-03-01): 27/28 mean prediction

|                     |   B3_h56 |   H17a |   H17b |
|:--------------------|---------:|-------:|-------:|
| ('priv', 'weekday') |   0.1579 | 0.1155 | 0.097  |
| ('priv', 'weekend') |   0.4199 | 0.3072 | 0.4156 |
| ('pub', 'weekday')  |   0.1604 | 0.1174 | 0.0988 |
| ('pub', 'weekend')  |   0.4281 | 0.3132 | 0.4246 |

|                           |      H17a |      H17b |
|:--------------------------|----------:|----------:|
| rms_diff_vs_B3            | 0.0396686 | 0.0292785 |
| pearson_vs_B3             | 0.996422  | 0.998276  |
| trip_weight_share_changed | 0.302354  | 0.302354  |
| non_27_28_identical       | 1         | 1         |


## 3. Builder's application of the pre-registered rule (the verdict belongs to the CDO's EVAL)

| condition | H17a | H17b |
|---|---|---|
| 1. F4_GQ 97.5% CI entirely below 0 | **no** (−0.0756..+0.0141) | yes (−0.0705..−0.0224) |
| 2. no CS-QZ-*/CSQZ_pool/CSR_all CI entirely above 0 | **no**: CS-QZ-25-03_all +0.0002..+0.0018 ✗ | yes (CS-QZ-25-03_all −0.0003..+0.0030 is n.s.) |
| 3. F1/F3/F2 and CS-QB bit-identical; tests and D2 pass | yes | yes |
| 4. clean rerun reproduces | in-process rerun identical; the CDO's clean rerun is pending | same |
| **rule outcome** | **REJECT** (mechanism; both clauses) | **SLOT2_CANDIDATE, pending the clean rerun (4)** |

The H17b-vs-H17a selection clause doesn't apply because only H17b qualifies. The paired H17b − H17a F4_GQ CI, −0.0438..+0.0139, is reported for completeness.
