# Handoff: 2026-11-16 (Claude Code, session 3, Phase 3 exp 2 done)

## Done
- **Phase 1** (2026-11-15): data audit, protocol v2, baselines B0–B3. See `reports/data_audit.md` and `reports/baselines.md`.
- **Phase 2** (2026-11-16, git `6b43532`, ledger E014–E031, full tables in `reports/phase2.md`):
  - **Protocol v3** adds cold-start scenarios (CSR, a real launch, plus CS-QZ and CS-QB, simulated new routes) and a cold-start gate. See `specs/validation_protocol.md`.
  - **Exp 1, cold start:** B4, a horizon-blended short/long level, swept over τ, long half-life and month seasonality. Light-shrinkage B3 (m_level=2) also tested.
  - **Exp 2:** stacked-cutoff LightGBM (`src/ady/gbm.py`): monthly cutoffs from 2024-07, 122-day horizon, 1/n_segments weights, num_threads=2, deterministic, early stopping on an inner 61-day holdout, 2 capacity settings × 2 targets.
  - **Exp 3, holidays:** calendar-feature ablations, plus holiday-day vs ordinary-day scoring on F1 and F2.
  - **Tests:** 21 pass. New D2 tests cover B4, the GBM feature builder (batch vs single-row, label-blind) and the cold-start truncation. One cross-row feature was caught and fixed (F-19). All scores were unchanged.

- **Phase 3, exp 1: route-aware level prior (H9)** (2026-11-16, code `9dc4fc9` + `4c21371`, ledger E032–E040, report `reports/phase3_exp1.md`):
  - New isolated model **B5** (`src/ady/route_prior.py`): B3 with a train → route → network level prior. Strength is fixed, empirical-Bayes, or calibrated by a pre-cutoff backtest (`*_bt`, labelled post hoc). B5(global, m=10) is bit-identical to B3 (tested).
  - **Not promoted.** It fixes the 27/28 F4 bias (+0.134 → +0.035) but is significantly worse on F2-warm and on CS-QB-25-03 and -25-11. mean3_warm never improves. The history backtest favours strong shrinkage, so the right strength for 27/28 can't be validated (F-20, F-21).
  - **Diagnostic:** the dominant 27/28 error is the flattened weekend/weekday ratio (true ratio 4–5×, predicted about 1.8×), not the level (F-22). That gives the new H12.
  - Tests: 35 pass (14 new for B5: B3 equivalence on 4 folds; row, single-row and label-blind checks; determinism).

- **Phase 3, exp 2: route-pooled day-of-week factor H12** (code `83b38e0`, results `1a8ff05`, ledger E041–E042, report `reports/phase3_exp2.md`):
  - Isolated component `src/ady/dow_pool.py`. It pulls a daily-service train's day-of-week factor toward the route's pooled factor instead of toward 1. Rules fixed before the run: daily-service balance ≥ 0.5, mf = 5 as in B3. Non-daily trains are bit-identical to B3 (tested).
  - **Not promoted.**
    - B3 + H12: F4 on 27/28 0.256 → 0.250 (CI spans 0); CS-QZ slightly worse (CI).
    - B5_r50 + H12: F4 on 27/28 0.256 → 0.229, CI < 0 even after Bonferroni, but it keeps B5's F2 and CS-QB losses.
    - Mechanism: 27 peaks Saturday and 28 peaks Sunday, and route pooling blurs the two (F-24–F-26).
  - Tests: 44 pass (9 new: hand-computed factor, non-daily trains identical to B3 on 4 folds, D2 batch, subset, single-row, shuffled-label and determinism for both H12 configs).

## Champion (unchanged): B3_h56
| | F1 | F3 | F2 (all / warm) | F4 | CSR | CS_pool | mean3_warm |
|---|---|---|---|---|---|---|---|
| **B3_h56** | 0.1238 | 0.0908 | 0.1934 / 0.0981 | 0.1603 | 0.0807 | **0.1083** | **0.1042** |
| B2_h56 (ref) | 0.1308 | 0.0888 | 0.1967 / 0.1067 | 0.1500 | 0.0802 | 0.1176 | 0.1088 |
| B3_h56_ml2 | 0.1241 | 0.0886 | 0.2000 / 0.1013 | 0.1502 | 0.0795 | 0.1139 | 0.1047 |
| B4_t14 | 0.1251 | 0.0898 | 0.2042 / 0.1001 | 0.1469 | 0.0788 | 0.1139 | 0.1050 |
| G_resid_l31 | 0.1209 | 0.0837 | 0.1902 / 0.1091 | 0.1702 | 0.1018 | 0.1177 | 0.1046 |
| B5_route_eb (exp 1 primary) | 0.1240 | 0.0881 | 0.1954 / 0.1027 | 0.1492 | 0.0813 | 0.1200 | 0.1050 |
| B5_route_m10_r50 (best trade-off) | 0.1239 | 0.0892 | 0.1941 / 0.0998 | 0.1531 | 0.0806 | 0.1096 | 0.1043 |
| B3_h56 + H12 (exp 2) | 0.1238 | 0.0908 | 0.1934 / 0.0981 | 0.1571 | — | — | 0.1043 |
| B5_route_m10_r50 + H12 (exp 2) | 0.1239 | 0.0892 | — / 0.0998 | 0.1467 | — | — | 0.1043 |

These are validation scores only. Nothing has been submitted.

## Failed or rejected (reasons in the ledger)
- **B4 τ-blend:** helps F4, hurts F1 and F2.
- **Month-of-year index:** confounded with trend.
- **Raw-target GBM:** cold-start collapse.
- **Residual GBM:** wins on 709/710 and F3, loses on the core 731–734 and on cold start. Unstable when `month` is dropped.
- The 709 regime drop rule is from Phase 1.
- **B5 route-aware level prior** (all 9 variants): F2 and CS-QB losses. See `reports/phase3_exp1.md`.

## Unresolved risks
1. **Gəncə–Qəbələ (30% of test).** Level: a route prior fixes the F4 bias, but whether 27/28 revert toward the network mean can't be validated (F-21). The larger error is the weekend/weekday contrast (F-22). Its last 2 weeks of history sit at about 0.07 against about 0.2 earlier.
2. **709/710 (9%):** 0.15–0.28 WRMSE driven by trainset-regime bias.
3. **Holiday days** score 0.15–0.17 against about 0.11 for ordinary days. The 11-day March 2026 block has no analog.
4. **Unconfirmed before any submission:** AI-assisted coding permission (D3), competition enrolment, and the daily submission limit.
5. Weekend-transfer holiday days (e.g. Mar 9 and May 11, 2026) aren't encoded (A8).

## Next actions (ranked by expected benefit ÷ cost; each needs approval, none started)
1. **Decide how to treat the 27/28 level (a structural assumption, F-21).** Validation can't settle it. Either keep B3 (safe on the guardrails) or consciously use B5_r50 + H12 as the **second final selection** (D4 allows two). That is a judgement call for Toghrul, not a promotion.
2. **H13, direction-preserving weekend pooling.** Pool only the weekday-vs-weekend contrast and keep each train's own Sat/Sun split (F-26). Cheap.
3. **H11, a 709/710 trainset-regime feature.** Cheap. It is also the source of the CS-QB losses that block B5.

Submission limits per the user: 5/day, 100 total. Nothing has been submitted.

## Resume
```
cd ~/Projects/ady-datarace && uv sync && uv run pytest -q            # 44 tests
uv run python scripts/run_phase2.py                                   # ~165 s, ~290 MB peak, appends 18 ledger rows
uv run python scripts/run_phase2.py G_resid,B4_t14                    # subset (+B3_h56 ref) -> reports/phase2_extra.md
uv run python scripts/run_phase3_exp1.py                              # ~30 s, ~125 MB, B5 level prior, appends 9 ledger rows
uv run python scripts/run_phase3_exp2.py                              # ~30 s, ~175 MB, H12, appends 2 ledger rows
```
Check `free -h` first: the GBM runs use up to about 300 MB and 2 threads.
