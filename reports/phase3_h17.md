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
