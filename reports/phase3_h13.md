# Phase 3, H13: direction-preserving weekday/weekend pooling

## 1. Pre-registration (written and committed before any H13 score was computed)

### What B3 and H12 do (from the code)
- **Trip ratio.** For each history trip, `r = trip mean occupancy / (that train's mean over the same calendar month)` (`baselines._trip_table`). History means rows with `trip_date < cutoff` (`validation.split`). The day-of-week factors are computed only from those rows.
- **B3.** `f(i,d) = (Σ_{trips of i on weekday d} r + mf) / (n_id + mf)`, with mf = 5. The factor is shrunk toward 1.
- **H12.** Same, but shrunk toward a route factor `f(route,d)`. That route factor pools the route's daily-service trains on weekday d, and is itself shrunk toward 1.
  - For 27/28 this averages 27's Saturday peak with 28's Sunday peak (F-26).

### H13 factorization
Weekday class `k(d)`: **weekday** = Mon–Fri (d = 0..4), **weekend** = Sat–Sun (d = 5, 6). Azerbaijan has a five-day work week, so this split comes from the calendar, not from the data.

```
f13(i,d) = C(i,k(d)) × S(i,d)

contrast (pooled):   C(route,k) = (Σ_{daily trains j on route} Σ_{trips of j in class k} r + mf) / (n_route,k + mf)
                     C(i,k)     = (Σ_{trips of i in k} r + mf · C(route,k)) / (n_ik + mf)
split (own only):    q          = r / rbar(i,k)          rbar(i,k) = unshrunk mean of r over train i's trips in class k
                     S(i,d)     = (Σ_{trips of i on d} q + mf) / (n_id + mf)       (shrunk toward 1, no pooling)
```

- **Shared:** only `C`, the level of each weekday class relative to the train's monthly mean. This is the weekday-vs-weekend contrast.
- **Train-specific:** `S`, how a train's weekday-class level is split across the days inside that class. This keeps 27's Saturday peak and 28's Sunday peak, and each train's own weekday shape. It is regularised toward 1 (an even split) exactly as B3 regularises its factor.

### Pooling population, eligibility and strength (all reused, none chosen for H13)
- **Eligibility.** Same daily-service rule as H12 (`dow_pool.daily_trains`, DAILY_BALANCE = 0.5). It is computed from pre-cutoff history.
- **Non-daily trains** (709/710, 71–74, 735/736): B3's factor exactly. They are neither pooled nor changed.
- **Pooling population.** Daily-service trains on the same `route`, in pre-cutoff history. For Gəncə–Qəbələ that is 27 + 28.
- **Strength.** mf = 5 for every shrinkage (B3's value). No new tuned parameter, no grid.
- **Everything else frozen:** level (B3 or B5_route_m10_r50), holiday factor, segment profile, half-life 56. The holiday factor is re-estimated on `r / f`, exactly as B3 does with its own factor.

### Comparisons, metrics and decision rule (fixed now)
- **Configurations:**
  1. B3_h56 (reference)
  2. B3_h56 + H13
  3. B5_route_m10_r50 (diagnostic reference)
  4. B5_route_m10_r50 + H13 (interaction diagnostic)
  - B3_h56 + H12 is re-run as context only. It is not a candidate.
- **Bootstrap.** Paired trip-level bootstrap with CI(candidate − matching base): 2000 resamples, seed 0, negative = better.
  - Matching bases: B3+H13 vs B3; B5r50+H13 vs B5r50. Both are also reported against B3_h56, the champion, because promotion is relative to the champion.
- **Multiplicity.** The two H13 candidates use Bonferroni over 2 comparisons (97.5% CI) on the primary targets (F4, F4 27/28, pooled CS-QZ). Per-fold guardrails use 95% CIs (stricter for detecting harm).
- **Primary:** F4 (overall, 27, 28, 27+28) and CS-QZ (3 scenarios plus pooled).
- **Guardrails:** CS-QB, F1, F2 warm, F3, core 731–734 on every fold, and CSR.
- **Promotion (protocol v2/v3, unchanged):**
  1. mean3_warm improves, with the CI below 0 on ≥ 2 of F1/F3/F2 and none clearly above 0;
  2. the cold-start gate holds (not significantly worse on F4 or on most CS-QZ);
  3. no significant guardrail damage;
  4. tests pass and a rerun is identical.
- **Expected mechanism if H13 is right:** relative to H12, the Saturday bias on 27/28 falls (the H12 Saturday overshoot disappears), weekday bias stays about the H12 value, and core/CS-QZ move less than under H12, because their small per-train shape is kept.
- **Expected cost:** ~30 s, < 200 MB.
