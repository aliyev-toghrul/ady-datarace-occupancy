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

## 2. Results (calendar v2)

`scripts/run_phase3_h15.py` at git `f7edbbe`, 2026-11-23 13:30. Wall 60 s, peak RSS 157 MB, 4 CPUs.
B3_h56 here equals the champion's predictions: **True**. Deterministic rerun identical: **True**. F3 bit-identical to B3 (no long blocks in F3): {'B3_h56': True, 'H15a': False, 'H15b': False, 'H15ab': False, 'H5': False, 'B3_h42': False, 'B3_h70': False}.
Sign convention: CI of WRMSE(candidate) − WRMSE(B3_h56), 2000 trip resamples, seed 0. Negative = better. ✓ = CI < 0, ✗ = CI > 0. `*_hol` = warm rows with a non-normal daytype. `CS_hol` = holiday rows pooled over CSR and CS-QZ/QB.

### Scores (official WRMSE)

|        |   F1_all |   F1_early |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F1_hol |   F1_norm |   F2_hol |   F2_norm |   F4_all |   F4_GQ |   CSR_all |   CSQZ_pool |   CSQB_pool |   F1_core |   F3_core |   F2_core |   F1_709 |   F2_709 |
|:-------|---------:|-----------:|---------:|---------:|----------:|-------------:|---------:|----------:|---------:|----------:|---------:|--------:|----------:|------------:|------------:|----------:|----------:|----------:|---------:|---------:|
| B3_h56 |   0.1226 |     0.1381 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1498 |    0.1038 |   0.1481 |    0.1981 |   0.1604 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0707 |    0.0629 |   0.2424 |   0.2484 |
| H15a   |   0.1223 |     0.136  |   0.0908 |   0.1925 |    0.0963 |       0.1031 |   0.149  |    0.1038 |   0.1475 |    0.1981 |   0.1604 |  0.2562 |    0.0807 |      0.0789 |      0.263  |    0.0911 |    0.0705 |    0.0635 |   0.2401 |   0.2462 |
| H15b   |   0.1236 |     0.139  |   0.0908 |   0.1914 |    0.0964 |       0.1036 |   0.152  |    0.1037 |   0.1478 |    0.1968 |   0.1603 |  0.256  |    0.0812 |      0.0794 |      0.2664 |    0.0912 |    0.0707 |    0.0629 |   0.2448 |   0.2482 |
| H15ab  |   0.1234 |     0.1373 |   0.0908 |   0.1914 |    0.0963 |       0.1035 |   0.1516 |    0.1038 |   0.1475 |    0.1968 |   0.1604 |  0.256  |    0.0818 |      0.08   |      0.2662 |    0.0917 |    0.0706 |    0.0635 |   0.2429 |   0.2463 |
| H5     |   0.1178 |     0.1302 |   0.0898 |   0.2117 |    0.0992 |       0.1023 |   0.1419 |    0.1013 |   0.1384 |    0.2202 |   0.1622 |  0.2626 |    0.0778 |      0.0788 |      0.2487 |    0.0924 |    0.071  |    0.0696 |   0.2192 |   0.2424 |
| B3_h42 |   0.1228 |     0.1381 |   0.0904 |   0.189  |    0.0967 |       0.1033 |   0.1499 |    0.1041 |   0.1495 |    0.1939 |   0.1602 |  0.257  |    0.0816 |      0.0793 |      0.2625 |    0.0911 |    0.0699 |    0.0625 |   0.2421 |   0.2505 |
| B3_h70 |   0.1228 |     0.1386 |   0.0912 |   0.1952 |    0.0963 |       0.1034 |   0.1502 |    0.1037 |   0.147  |    0.2011 |   0.1607 |  0.256  |    0.0798 |      0.0787 |      0.264  |    0.0903 |    0.0712 |    0.0633 |   0.2439 |   0.2467 |

### Paired trip bootstrap (95%)

|                 | F1 warm            | F3 warm            | F2 warm          | F1_early           | F1_hol             | F2_hol             | F12_hol            | CS_hol             | F4                 | CSR                | CS-QZ-25-03        | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F1_core            | F3_core            | F2_core            | F1_709             | F2_709             | F4_27+28           | better/worse   |
|:----------------|:-------------------|:-------------------|:-----------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:---------------|
| H15a − B3_h56   | -0.0030..+0.0021   | -0.0001..+0.0002   | -0.0016..+0.0015 | -0.0076..+0.0032   | -0.0062..+0.0047   | -0.0073..+0.0064   | -0.0054..+0.0039   | -0.0012..+0.0006   | -0.0001..+0.0003   | -0.0005..+0.0008   | -0.0008..+0.0008   | +0.0000..+0.0001 ✗ | -0.0000..-0.0000 ✓ | -0.0014..+0.0001   | -0.0001..+0.0003   | -0.0000..-0.0000 ✓ | -0.0009..+0.0016   | -0.0002..-0.0001 ✓ | -0.0001..+0.0014   | -0.0115..+0.0065   | -0.0085..+0.0047   | -0.0000..-0.0000 ✓ | 4/1            |
| H15b − B3_h56   | +0.0002..+0.0018 ✗ | +0.0000..+0.0000 ✗ | -0.0003..+0.0002 | -0.0003..+0.0021   | +0.0004..+0.0040 ✗ | -0.0012..+0.0007   | +0.0002..+0.0029 ✗ | +0.0014..+0.0081 ✗ | -0.0002..+0.0000   | +0.0003..+0.0013 ✗ | -0.0006..+0.0011   | +0.0000..+0.0000 ✗ | -0.0001..+0.0027   | -0.0001..+0.0146   | -0.0004..-0.0001 ✓ | -0.0043..+0.0038   | +0.0001..+0.0010 ✗ | +0.0000..+0.0001 ✗ | -0.0002..+0.0001   | -0.0005..+0.0053   | -0.0009..+0.0007   | -0.0004..-0.0001 ✓ | 2/9            |
| H15ab − B3_h56  | -0.0020..+0.0033   | -0.0001..+0.0002   | -0.0016..+0.0015 | -0.0061..+0.0045   | -0.0036..+0.0078   | -0.0074..+0.0064   | -0.0035..+0.0058   | +0.0026..+0.0100 ✗ | -0.0002..+0.0002   | +0.0005..+0.0023 ✗ | -0.0002..+0.0038   | +0.0000..+0.0002 ✗ | +0.0000..+0.0029 ✗ | -0.0007..+0.0143   | -0.0005..+0.0001   | -0.0041..+0.0040   | -0.0003..+0.0024   | -0.0001..-0.0001 ✓ | -0.0002..+0.0014   | -0.0086..+0.0099   | -0.0083..+0.0046   | -0.0004..-0.0001 ✓ | 2/4            |
| H5 − B3_h56     | -0.0065..-0.0030 ✓ | -0.0017..-0.0002 ✓ | -0.0039..+0.0097 | -0.0106..-0.0047 ✓ | -0.0107..-0.0047 ✓ | -0.0257..+0.0077   | -0.0131..-0.0034 ✓ | -0.0227..-0.0019 ✓ | -0.0016..+0.0054   | -0.0032..-0.0023 ✓ | +0.0018..+0.0027 ✗ | +0.0001..+0.0003 ✗ | -0.0044..-0.0024 ✓ | -0.0487..-0.0359 ✓ | +0.0080..+0.0116 ✗ | -0.0509..+0.0541   | +0.0012..+0.0024 ✗ | +0.0002..+0.0003 ✗ | +0.0051..+0.0084 ✗ | -0.0266..-0.0193 ✓ | -0.0328..+0.0217   | +0.0014..+0.0116 ✗ | 10/7           |
| B3_h42 − B3_h56 | +0.0001..+0.0004 ✗ | -0.0007..-0.0000 ✓ | -0.0004..+0.0008 | -0.0003..+0.0003   | -0.0002..+0.0004   | +0.0001..+0.0027 ✗ | +0.0001..+0.0009 ✗ | -0.0008..-0.0004 ✓ | -0.0008..+0.0005   | +0.0010..+0.0012 ✗ | -0.0003..-0.0001 ✓ | -0.0000..+0.0003   | +0.0012..+0.0016 ✗ | -0.0028..-0.0021 ✓ | +0.0011..+0.0017 ✗ | -0.0003..-0.0000 ✓ | +0.0003..+0.0007 ✗ | -0.0012..-0.0004 ✓ | -0.0009..+0.0001   | -0.0008..+0.0002   | +0.0001..+0.0040 ✗ | +0.0002..+0.0015 ✗ | 6/9            |
| B3_h70 − B3_h56 | -0.0000..+0.0003   | +0.0003..+0.0006 ✗ | -0.0006..+0.0003 | +0.0002..+0.0008 ✗ | +0.0001..+0.0007 ✗ | -0.0021..+0.0000   | -0.0004..+0.0004   | +0.0003..+0.0007 ✗ | +0.0000..+0.0007 ✗ | -0.0008..-0.0006 ✓ | +0.0001..+0.0002 ✗ | -0.0001..+0.0000   | -0.0009..-0.0007 ✓ | +0.0017..+0.0022 ✗ | -0.0008..-0.0005 ✓ | -0.0001..+0.0000   | -0.0006..-0.0002 ✓ | +0.0003..+0.0007 ✗ | +0.0002..+0.0006 ✗ | +0.0012..+0.0018 ✗ | -0.0032..+0.0000   | -0.0003..-0.0001 ✓ | 5/10           |

### Test-period exposure: mean prediction by window × group × daytype (aggregates only; fit on all history < 2026-03-01)

|                                   |   B3_h56 |   H15a |   H15b |   H15ab |    H5 |   B3_h42 |   B3_h70 |
|:----------------------------------|---------:|-------:|-------:|--------:|------:|---------:|---------:|
| ('priv', '27/28', 'long_first')   |    0.308 |  0.308 |  0.301 |   0.301 | 0.305 |    0.309 |    0.309 |
| ('priv', '27/28', 'long_last')    |    0.324 |  0.324 |  0.34  |   0.34  | 0.32  |    0.324 |    0.324 |
| ('priv', '27/28', 'long_mid')     |    0.365 |  0.365 |  0.371 |   0.371 | 0.361 |    0.365 |    0.365 |
| ('priv', '27/28', 'normal')       |    0.22  |  0.22  |  0.22  |   0.22  | 0.218 |    0.22  |    0.22  |
| ('priv', '27/28', 'post_long')    |    0.167 |  0.167 |  0.172 |   0.172 | 0.165 |    0.167 |    0.167 |
| ('priv', '27/28', 'pre_long')     |    0.173 |  0.173 |  0.176 |   0.176 | 0.171 |    0.173 |    0.173 |
| ('priv', '709/710', 'long_first') |    0.491 |  0.492 |  0.487 |   0.487 | 0.497 |    0.493 |    0.488 |
| ('priv', '709/710', 'long_last')  |    0.445 |  0.444 |  0.453 |   0.452 | 0.452 |    0.451 |    0.441 |
| ('priv', '709/710', 'long_mid')   |    0.511 |  0.507 |  0.512 |   0.508 | 0.518 |    0.516 |    0.507 |
| ('priv', '709/710', 'normal')     |    0.515 |  0.515 |  0.515 |   0.514 | 0.523 |    0.52  |    0.511 |
| ('priv', '731-734', 'long_first') |    0.557 |  0.557 |  0.555 |   0.555 | 0.555 |    0.55  |    0.561 |
| ('priv', '731-734', 'long_last')  |    0.634 |  0.634 |  0.638 |   0.638 | 0.631 |    0.626 |    0.639 |
| ('priv', '731-734', 'long_mid')   |    0.571 |  0.57  |  0.572 |   0.571 | 0.569 |    0.565 |    0.576 |
| ('priv', '731-734', 'normal')     |    0.563 |  0.563 |  0.563 |   0.563 | 0.561 |    0.556 |    0.568 |
| ('priv', '731-734', 'post_long')  |    0.574 |  0.574 |  0.577 |   0.577 | 0.572 |    0.567 |    0.579 |
| ('priv', '731-734', 'pre_long')   |    0.577 |  0.577 |  0.577 |   0.578 | 0.574 |    0.57  |    0.581 |
| ('pub', '27/28', 'long_first')    |    0.307 |  0.307 |  0.3   |   0.3   | 0.305 |    0.308 |    0.308 |
| ('pub', '27/28', 'long_last')     |    0.157 |  0.157 |  0.165 |   0.165 | 0.155 |    0.157 |    0.157 |
| ('pub', '27/28', 'long_mid')      |    0.32  |  0.32  |  0.325 |   0.325 | 0.317 |    0.32  |    0.32  |
| ('pub', '27/28', 'normal')        |    0.218 |  0.218 |  0.218 |   0.218 | 0.216 |    0.219 |    0.219 |
| ('pub', '27/28', 'post_long')     |    0.177 |  0.177 |  0.183 |   0.183 | 0.175 |    0.177 |    0.177 |
| ('pub', '27/28', 'pre_long')      |    0.175 |  0.175 |  0.179 |   0.179 | 0.173 |    0.175 |    0.175 |
| ('pub', '709/710', 'long_first')  |    0.571 |  0.572 |  0.566 |   0.568 | 0.578 |    0.573 |    0.568 |
| ('pub', '709/710', 'long_last')   |    0.441 |  0.44  |  0.449 |   0.448 | 0.448 |    0.447 |    0.437 |
| ('pub', '709/710', 'long_mid')    |    0.526 |  0.517 |  0.527 |   0.518 | 0.534 |    0.531 |    0.522 |
| ('pub', '709/710', 'normal')      |    0.564 |  0.563 |  0.564 |   0.563 | 0.572 |    0.57  |    0.559 |
| ('pub', '731-734', 'long_first')  |    0.565 |  0.565 |  0.563 |   0.563 | 0.563 |    0.559 |    0.57  |
| ('pub', '731-734', 'long_last')   |    0.627 |  0.627 |  0.63  |   0.63  | 0.624 |    0.619 |    0.632 |
| ('pub', '731-734', 'long_mid')    |    0.565 |  0.563 |  0.565 |   0.564 | 0.563 |    0.558 |    0.569 |
| ('pub', '731-734', 'normal')      |    0.562 |  0.563 |  0.562 |   0.562 | 0.56  |    0.556 |    0.567 |
| ('pub', '731-734', 'post_long')   |    0.558 |  0.558 |  0.561 |   0.561 | 0.556 |    0.551 |    0.562 |
| ('pub', '731-734', 'pre_long')    |    0.575 |  0.576 |  0.576 |   0.577 | 0.573 |    0.569 |    0.58  |


## 3. Verdicts (pre-registered rules from §1, applied as written)

| Config | Rule | Verdict | Deciding cells |
|---|---|---|---|
| H15a | holiday-local | **REJECT** (by the letter) | Item 1 fails: F12_hol −0.0054..+0.0039. Item 4 fails: CS-QZ-25-07 is +0.0000..+0.0001 ✗, which is economically zero. Point estimates lean favourable: F1_early 0.1381 → 0.1360, F1_hol 0.1498 → 0.1490, mean3_warm 0.1033 → 0.1031, but no CI excludes 0. Substantively: *no evidence* |
| H15b | holiday-local | **REJECT** | F1 warm ✗, F12_hol ✗, CS_hol ✗ (+0.0014..+0.0081), CSR ✗. The pooled network holiday factor does **not** transfer to a new route. The mechanism is refuted on the cold-route scenarios built to test it |
| H15ab | diagnostic | **REJECT** | CS_hol ✗, CSR ✗, CS-QZ-25-11 ✗ |
| H5 | standard | **INCONCLUSIVE, not eligible** | mean3_warm 0.1033 → 0.1023 (under the 0.002 noise bar). F1 and F3 warm ✓, F2 warm n.s. The cold-start gate fails: CS-QZ-25-03 ✗, CS-QZ-25-07 ✗, F4 27+28 ✗. **Core regresses on all three folds** (F1_core, F3_core, F2_core ✗; F2_core +0.0051..+0.0084). The gain comes almost entirely from 709/710 (F1_709 −0.027..−0.019). Extra trains ran on most days of Sep–Dec 2025 (73/74), so zeroing those days drops most of the recent 709/710 regime history. That is H11 by accident, not substitution. At test time it **raises** 709/710 (+0.008), the direction the public LB already penalised for H11b |
| B3_h42 | standard | **REJECT** | F1 warm ✗ (+0.0001..+0.0004), F12_hol ✗, CSR ✗ |
| B3_h70 | standard | **REJECT** | F3 warm ✗ (+0.0003..+0.0006), F1_early ✗ |

**Correction to a pre-stated expectation:** F3 is *not* bit-identical under H15a/H15b. The holiday factor divides history trips into the level (`level = tmean / f`), so a change in the factor moves every row's level slightly. The F3 effect is about ±0.0002, n.s.

### What this says about the public-window gap
- **Calendar factors cannot close it.** At test time, H15a moves 731–734 by ≤ 0.002 and 709/710 `long_mid` by −0.009, and leaves 27/28 unchanged (no holiday history). The remaining public-window error sits in 709/710 and 27/28 levels, not in the shape of the holiday block.
- **27/28 holiday behaviour is unidentifiable before the cutoff.** The route has seen no long block. Borrowing the network effect (H15b) is refuted on CS. So B3 predicts a flat holiday factor of 1.0 for 27/28 (~30% of test weight), and no validated alternative exists.
- **The public LB carries one usable signal:** raising 709/710 hurt (H11b +0.0052). Adjusting 709/710 *down* to match would be tuning to the public LB (AGENTS.md §1), so it is not done.
- **No challenger passed. No submission file was built.** The champion remains B3_h56.

## 4. H16 pre-registration (added after §3; committed before any H16 score)
**Status: post hoc.** This was added after the H15 queue came back negative, as the one remaining mechanism-based idea. Read the verdict as exploratory evidence.
- **H16 (`hol_daily=True`):** the `(direction, daytype)` holiday factors are estimated only from trips on or after 2024-06-14 (daily service). Before that date trains ran mainly on weekends, so holiday-block demand was concentrated differently, and the Novruz 2024 block comes from that era. Day-of-week factors, levels and profiles are unchanged. A combination with no daily-era history gets factor 1.
- **Rule:** the holiday-local rule from §1, unchanged. One config, no tuning.
- **Expectation:** small. F1 loses Novruz 2024 as its only Novruz analog. That could hurt F1_hol as easily as help it. Expected verdict: INCONCLUSIVE.

## 5. H16 results (calendar v2)

`scripts/run_phase3_h15.py` at git `b9ee73a`, 2026-11-23 13:34. Wall 11 s, peak RSS 153 MB, 4 CPUs.
B3_h56 here equals the champion's predictions: **True**. Deterministic rerun identical: **True**. F3 bit-identical to B3 (no long blocks in F3): {'B3_h56': True, 'H16': False}.
Sign convention: CI of WRMSE(candidate) − WRMSE(B3_h56), 2000 trip resamples, seed 0. Negative = better. ✓ = CI < 0, ✗ = CI > 0. `*_hol` = warm rows with a non-normal daytype. `CS_hol` = holiday rows pooled over CSR and CS-QZ/QB.

### Scores (official WRMSE)

|        |   F1_all |   F1_early |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F1_hol |   F1_norm |   F2_hol |   F2_norm |   F4_all |   F4_GQ |   CSR_all |   CSQZ_pool |   CSQB_pool |   F1_core |   F3_core |   F2_core |   F1_709 |   F2_709 |
|:-------|---------:|-----------:|---------:|---------:|----------:|-------------:|---------:|----------:|---------:|----------:|---------:|--------:|----------:|------------:|------------:|----------:|----------:|----------:|---------:|---------:|
| B3_h56 |   0.1226 |     0.1381 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1498 |    0.1038 |   0.1481 |    0.1981 |   0.1604 |  0.2562 |    0.0805 |      0.0789 |      0.2633 |    0.0906 |    0.0707 |    0.0629 |   0.2424 |   0.2484 |
| H16    |   0.123  |     0.1366 |   0.0918 |   0.193  |    0.0982 |       0.1043 |   0.148  |    0.1059 |   0.1561 |    0.1977 |   0.1599 |  0.2561 |    0.0792 |      0.079  |      0.263  |    0.0906 |    0.0707 |    0.0628 |   0.2439 |   0.2558 |

### Paired trip bootstrap (95%)

|              | F1 warm          | F3 warm            | F2 warm            | F1_early         | F1_hol           | F2_hol             | F12_hol          | CS_hol             | F4                 | CSR                | CS-QZ-25-03        | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F1_core          | F3_core            | F2_core          | F1_709           | F2_709             | F4_27+28           | better/worse   |
|:-------------|:-----------------|:-------------------|:-------------------|:-----------------|:-----------------|:-------------------|:-----------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-----------------|:-------------------|:-----------------|:-----------------|:-------------------|:-------------------|:---------------|
| H16 − B3_h56 | -0.0028..+0.0039 | +0.0005..+0.0015 ✗ | +0.0002..+0.0033 ✗ | -0.0068..+0.0043 | -0.0091..+0.0062 | +0.0019..+0.0133 ✗ | -0.0051..+0.0068 | -0.0013..-0.0003 ✓ | -0.0009..-0.0000 ✓ | -0.0020..-0.0007 ✓ | +0.0001..+0.0001 ✗ | +0.0000..+0.0000 ✗ | +0.0001..+0.0002 ✗ | -0.0006..-0.0005 ✓ | -0.0002..-0.0002 ✓ | +0.0001..+0.0002 ✗ | -0.0006..+0.0005 | -0.0001..-0.0000 ✓ | -0.0003..+0.0000 | -0.0108..+0.0141 | +0.0013..+0.0133 ✗ | -0.0001..-0.0000 ✓ | 7/8            |

### Test-period exposure: mean prediction by window × group × daytype (aggregates only; fit on all history < 2026-03-01)

|                                   |   B3_h56 |   H16 |
|:----------------------------------|---------:|------:|
| ('priv', '27/28', 'long_first')   |    0.308 | 0.308 |
| ('priv', '27/28', 'long_last')    |    0.324 | 0.324 |
| ('priv', '27/28', 'long_mid')     |    0.365 | 0.364 |
| ('priv', '27/28', 'normal')       |    0.22  | 0.22  |
| ('priv', '27/28', 'post_long')    |    0.167 | 0.167 |
| ('priv', '27/28', 'pre_long')     |    0.173 | 0.172 |
| ('priv', '709/710', 'long_first') |    0.491 | 0.484 |
| ('priv', '709/710', 'long_last')  |    0.445 | 0.442 |
| ('priv', '709/710', 'long_mid')   |    0.511 | 0.491 |
| ('priv', '709/710', 'normal')     |    0.515 | 0.522 |
| ('priv', '731-734', 'long_first') |    0.557 | 0.555 |
| ('priv', '731-734', 'long_last')  |    0.634 | 0.63  |
| ('priv', '731-734', 'long_mid')   |    0.571 | 0.571 |
| ('priv', '731-734', 'normal')     |    0.563 | 0.563 |
| ('priv', '731-734', 'post_long')  |    0.574 | 0.573 |
| ('priv', '731-734', 'pre_long')   |    0.577 | 0.579 |
| ('pub', '27/28', 'long_first')    |    0.307 | 0.307 |
| ('pub', '27/28', 'long_last')     |    0.157 | 0.157 |
| ('pub', '27/28', 'long_mid')      |    0.32  | 0.32  |
| ('pub', '27/28', 'normal')        |    0.218 | 0.218 |
| ('pub', '27/28', 'post_long')     |    0.177 | 0.177 |
| ('pub', '27/28', 'pre_long')      |    0.175 | 0.175 |
| ('pub', '709/710', 'long_first')  |    0.571 | 0.559 |
| ('pub', '709/710', 'long_last')   |    0.441 | 0.439 |
| ('pub', '709/710', 'long_mid')    |    0.526 | 0.504 |
| ('pub', '709/710', 'normal')      |    0.564 | 0.572 |
| ('pub', '731-734', 'long_first')  |    0.565 | 0.563 |
| ('pub', '731-734', 'long_last')   |    0.627 | 0.623 |
| ('pub', '731-734', 'long_mid')    |    0.565 | 0.564 |
| ('pub', '731-734', 'normal')      |    0.562 | 0.562 |
| ('pub', '731-734', 'post_long')   |    0.558 | 0.557 |
| ('pub', '731-734', 'pre_long')    |    0.575 | 0.578 |


### H16 verdict: **REJECT**
mean3_warm got worse (0.1033 → 0.1043). F3 warm ✗ (+0.0005..+0.0015) and F2 warm ✗ (+0.0002..+0.0033). F2_hol ✗ (+0.0019..+0.0133). F1_early's point estimate improved (0.1381 → 0.1366), but not significantly. The weekend-era holiday trips carry real information. Dropping them makes the factors noisier, which also leaks into the levels.
