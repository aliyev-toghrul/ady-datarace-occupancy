# Handoff: 2026-11-16 (Claude Code, H11b exploratory done)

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

- **Phase 3, H13: direction-preserving weekday/weekend pooling** (pre-registration + code `9950d83`, then runner, results, ledger E043–E044, report `reports/phase3_h13.md`):
  - Isolated component `src/ady/dow_split.py`: f = C(train, weekday|weekend) × S(train, day). C is pooled over the route's daily trains; S is the train's own split, shrunk toward even. mf = 5 and the daily-service rule are reused. Non-daily trains are bit-identical to B3.
  - **REJECT.**
    - F4 27+28: 0.273 vs B3 0.256 (CI spans 0). B5r50 + H13 = B5r50 (0.2411).
    - Weekday bias +0.18 → +0.12, but the weekend overshoots (Sat +0.36), because the high level is multiplied by a now-correct contrast (F-28).
    - The own Sat/Sun split is mostly erased by mf = 5 at 2–3 trips per day (F-29).
    - Main folds, core and CS-QB are unchanged. CS-QZ is unharmed.
  - Tests: 53 pass (9 new H13: hand-computed formula with mirrored peaks, non-daily trains bit-identical on 4 folds, post-cutoff label poisoning, D2 batch, subset, single-row, row order, shuffled labels and determinism for both configs).

- **Phase 3, H11: 709/710 reduced-trainset regime** (pre-registration + code + tests + runner `3b71ed8`, ledger E045–E046, report `reports/phase3_h11.md`):
  - Isolated `src/ady/regime.py`. ρ = the regime-vs-normal change in the 709/710 to 731–734 monthly level ratio, from pre-cutoff history only (≥ 2 months of each, else ρ = 1).
    - 709/710 history levels inside Apr–Nov 2025 are divided by ρ.
    - A predicted 709/710 row dated inside the window is multiplied by ρ. Row-local; never fires on test.
  - **INCONCLUSIVE, strong positive lean.**
    - mean3_warm 0.1042 → **0.1022** (best so far). F3 CI < 0; F2 warm 0.0981 → 0.0951 (CI spans 0); F1 inert by construction.
    - 709/710 bias removed (test-like −0.104 → −0.004). The test has 39% regime weight in B3's 709/710 level.
    - Tiny significant side effects via glob: F2 core +0.0002, F4 27/28 +0.0009.
    - All CS scenarios identical, so H11 does **not** fix B5's CS-QB losses.
  - Tests: 63 pass (10 new H11: ρ recovers a known synthetic factor, inert where ρ is undefined, target multiplier only on 709/710 inside the window, post-cutoff label poisoning, D2 batch, subset, single-row, row order, shuffled labels and determinism).

- **Calendar v2 (final audit A-1)** (pre-registration, patch, tests and runner `d93ea87`; ledger rows `*_calv2`; report `reports/calendar_v2.md`):
  - 12 official non-working days and one working-day override were added, all verified against the original pages. v1 is frozen as `calendar_table(version="v1")` and reproduces E001–E046.
  - **Champion B3_h56 on v2: mean3_warm 0.1033** (v1: 0.1042). Holiday days improve.
  - **No verdict changed.** H11 on v2: 0.1011, still INCONCLUSIVE with a strong positive lean. B5r50 + H12: 27/28 gain significant, F2/CS-QB losses remain.
  - Tests: 84 pass (21 new calendar tests).
  - **From now on, compare only runs on the same calendar version.**

- **H11b (EXPLORATORY, post hoc, calendar v2)** (pre-registration, code, 10 tests and runner `7b869e3`; ledger `*_B3_h56+H11b_calv2`; report `reports/phase3_h11b.md`):
  - H11 with `glob` kept on the uncorrected scale. Non-709/710 predictions are bit-identical to B3.
  - **INCONCLUSIVE.** mean3_warm 0.1033 → 0.1012, and the side effects are gone. But no main fold has CI < 0: F3 −0.0061 … +0.0002, F2 warm −0.0092 … +0.0029.
  - H11's earlier F3 ✓ was partly the glob shift helping the core trains (F-34).
  - Tests: 94 pass.

## Competition objective: a future outcome, not an active session goal
The top-3 private-leaderboard finish is the project's objective. It can only be known after the competition closes on **2026-11-30 15:00 Asia/Baku**, and it depends on submissions and final selections that only Toghrul makes. Agents should **not** run it as a session `/goal` or a stop condition. Each session should work on a bounded, approved task and stop at that task's boundary, with a handoff. (2026-11-16: a session `/goal` with this condition caused a repeated stop-hook loop after the authorized work was finished.)

## Champion (unchanged): B3_h56 (calendar v2 since 2026-11-16; the table below is calendar v1 history)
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
| B3_h56 + H13 (rejected) | 0.1238 | 0.0908 | — / 0.0981 | 0.1689 | — | — | 0.1042 |
| B5_route_m10_r50 + H13 (rejected) | 0.1238 | 0.0892 | — / 0.0997 | 0.1530 | — | — | 0.1043 |
| **B3_h56 + H11 (inconclusive, lean +)** | 0.1238 | 0.0876 | — / 0.0951 | 0.1593 | 0.0807 | 0.1083 | **0.1022** |
| B5_route_m10_r50 + H11 (diagnostic) | 0.1239 | 0.0875 | — / 0.0951 | 0.1512 | 0.0806 | 0.1096 | 0.1021 |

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
4. **Before any submission:** AI-assisted coding permission (D3) is now a user-confirmed organizer clarification (2026-11-20: permitted if not excessively conspicuous). Enrolment and the 5/day, 100 total limits come from Toghrul's screenshot.
5. Weekend-transfer holiday days (e.g. Mar 9 and May 11, 2026) aren't encoded (A8).

## Next actions (each needs approval, none started)
1. **709/710 regime: a judgement call for Toghrul, not a protocol promotion.** The validation folds can't resolve the effect: H11 and H11b are both INCONCLUSIVE.
   - **For** H11b in the final model: it is the cleanest form (others bit-identical to B3), the mechanism is documented by the organizers, ρ is stable at about 0.72, and 39% of B3's 709/710 test-level weight is regime-depressed (F-30).
   - **Against:** no fold-level significance, and H11b is post hoc.
   - Options: keep B3; or adopt B3 + H11b as one of the two final selections. Either requires Toghrul's explicit choice.
2. **27/28 second selection:** deferred.
3. **Final audit §9 items 1 and 4** after the final model choice, then a submission-file build. Each submission or final selection needs separate, explicit authorization. Nothing has been submitted.

Submission limits per the user: 5/day, 100 total. Platform screenshot (2026-11-16): daily 0/5, total 0/100, and the submit dialog is accessible, so enrolment looks done. Nothing has been submitted.

## Resume
```
cd ~/Projects/ady-datarace && uv sync && uv run pytest -q            # 94 tests
uv run python scripts/run_phase2.py                                   # ~165 s, ~290 MB peak, appends 18 ledger rows
uv run python scripts/run_phase2.py G_resid,B4_t14                    # subset (+B3_h56 ref) -> reports/phase2_extra.md
uv run python scripts/run_phase3_exp1.py                              # ~30 s, ~125 MB, B5 level prior, appends 9 ledger rows
uv run python scripts/run_phase3_exp2.py                              # ~30 s, ~175 MB, H12, appends 2 ledger rows
uv run python scripts/run_phase3_h13.py                               # ~50 s, ~165 MB, H13, appends results to reports/phase3_h13.md + 2 ledger rows
uv run python scripts/run_phase3_h11.py                               # ~50 s, ~140 MB, H11 (now runs on calendar v2; the original E045/E046 were v1)
uv run python scripts/run_calendar_v2.py                              # ~25 s, ~185 MB, calendar v1 vs v2 + v2 comparisons, appends 5 ledger rows
uv run python scripts/run_phase3_h11b.py                              # ~30 s, ~135 MB, H11b exploratory (calendar v2), appends 1 ledger row
```
Check `free -h` first: the GBM runs use up to about 300 MB and 2 threads.

Working tree note (2026-11-16): `AGENTS.md` (modified), `AGENTS.md.backup` and `prompts/` are the user's own uncommitted changes. They are deliberately left uncommitted.

## 2026-11-20 update: H12 independent review (Codex C2C-001)
- **D3** is now a user-confirmed organizer clarification (AI-assisted development permitted if not excessively conspicuous).
- **Codex reviewed H12** and raised four P1 findings. All four were accepted and corrected in documentation only. No model code changed. Details: `reports/phase3_exp2.md` §Review corrections, `reports/phase3_exp2_review.md`, F-35, ledger E053 (exploratory).
- **Champion unchanged:** B3_h56 on calendar v2.
- **Still Toghrul's decisions:** second final selection, and the final audit / submission file.

## 2026-11-22: final audit complete, submission files built (Claude Code)
- Toghrul authorized the final audit and the submission build. `reports/final_audit.md` part 2: all §9 items PASS for **B3_h56** and **B3_h56 + H11b** (calendar v2).
- Files (gitignored): `submissions/ady_B3_h56_calv2.csv` (sha256 3190e8c4…) and `submissions/ady_B3_h56_H11b_calv2.csv` (8d2c0863…). Rebuild with `uv run python scripts/make_submission.py` (commit 1e6127c; byte-identical in a clean clone).
- **Toghrul uploads and selects finals himself.** Plan: upload both, then select both as the two final solutions. Agents never upload.

## 2026-11-23: H14 blend experiment (Claude Code, branch `exp/h14-blend`)
- **Trigger:** an external "superpowers" plan (Novruz-2023 flag, `train_route_prior`, LightGBM 0.4 blend, target 0.064) was checked against the repo and **not executed**. Its numbers had no source: 0.13905 is E009's local CV, and the leaderboard top was never captured. Its one defensible idea became H14.
- **H14** (pre-registered at `99a0dc4` before any score): B3 + 0.5·(G_resid − B3) for trains ≥ 182 days old, otherwise B3. `src/ady/blend.py`, `scripts/run_phase3_h14.py` (64 s, 338 MB), `tests/test_h14_blend.py` (4 tests), report `reports/phase3_h14.md`, ledger E054–E056, F-36.
- **INCONCLUSIVE.** mean3_warm 0.1017 vs B3 0.1033 (inside noise). CI < 0 only on F3. The gain overlaps H11b on 709/710, and **F1 core is significantly worse**. 27/28 and every CS scenario are bit-identical to B3. Not a final candidate.
- **Tests: 98 pass.** No change to the champion, the submission script or the built files.
- **Branch:** the work is on `exp/h14-blend` (commits after `3bc39b0`). To keep it: `git switch master && git merge --ff-only exp/h14-blend`. Not pushed.
- **2026-11-23 04:20 (+04):** `exp/h14-blend` was fast-forward merged into `master` (HEAD `f81637a`), and the branch has been deleted. Not pushed.

### Next actions (Toghrul)
1. Upload `submissions/ady_B3_h56_calv2.csv` and `submissions/ady_B3_h56_H11b_calv2.csv` yourself and note the public scores. They will probably be worse than validation: the public window holds the 11-day March block.
2. Select the finals (planned: both). Deadline 2026-11-30 15:00 Baku.
3. ~~Merge or delete `exp/h14-blend`.~~ Done: fast-forward merged into master.

## 2026-11-23: Public LB scores (from Toghrul's platform screenshot)
- Uploaded 2026-11-23 01:37–01:38 (platform time). Lower WRMSE is better.
  - `ady_B3_h56_calv2.csv`: **0.13905** (champion)
  - `ady_B3_h56_H11b_calv2.csv`: **0.14428**
- **H11b is discarded for finals.** It changes only 709/710 (~9% of trip weight), so a +0.0052 loss on the public window says the upward 709/710 level correction is wrong for Mar–Apr 2026. **B3_h56 stays the champion.**
- **Calibration:** the public score matches the local analog well. B3_h56's F1_early (2025-03-01…04-15) is 0.1380, and its public score is 0.1391. The gap from mean3_warm (0.1033) is the window (early spring plus the Novruz block), not a validation failure. F1_hol is 0.1498 vs F1_norm 0.1038.
- Correction to the H14 note above: 0.13905 is also E009's mean3, but it is B3_h56's actual public score. The external plan most likely quoted the LB after the 01:37 upload.
- Finals are not selected (0/2). If nothing is selected, the platform uses the 2 best public scores, which today means these two files. Selecting finals is Toghrul's job.

## 2026-11-23: autonomous March-gap sprint (Claude Code, branch `exp/autonomous-march`)
- Authorised by Toghrul (goal: close the March holiday/extra-train gap without core or cold-start regression). Plan: `docs/superpowers/AUTONOMOUS_PLAN.md`. Pre-registration: `reports/phase3_h15.md` §1, commit `6915e62`, made before any candidate score.
- **Result: no challenger passed. No submission file was built. The champion is still B3_h56.**
  - H15a (exodus/return split of the holiday block): REJECT, n.s.
  - H15b (pooled holiday factor for new routes): REJECT
  - H5 (extra-train de-bias): INCONCLUSIVE, not eligible because core gets worse
  - half-life 42/70: REJECT
  - H16 (post hoc, daily-era holiday factors): REJECT (F-42)
  - Ledger E057–E062, F-37…F-41.
- **Key fact (F-37):** local F1_early (0.1381) already predicts the public score (0.1391). The public-window error sits in 709/710 and 27/28 levels, not in the holiday shape. 27/28 holiday behaviour cannot be identified from pre-cutoff data.
- New code is opt-in only (`hol_scheme`, `hol_pool`, `extra_level` in `b3_level_profile`). The defaults are bit-identical to the champion (tested). **107 tests pass.** The runner takes 60 s and 157 MB.
- `master` is untouched by the sprint; it only got the public-LB doc commit `222f508`. To keep the sprint record: `git switch master && git merge --ff-only exp/autonomous-march`.

### Next actions (Toghrul)
1. Select finals before 2026-11-30 15:00 Baku. With 0/2 selected, the platform takes the 2 best public scores, which today means B3_h56 and B3+H11b. If you want H11b out, select B3_h56 explicitly (alone, or with a second file you choose).
2. Decide whether to merge `exp/autonomous-march` (documentation of negative results plus opt-in flags).

## 2026-11-23 evening: lab sprint TASK-001/002 (Builder Claude Code + CDO, branch `exp/s-001-h17-young`)
- **H17** (pre-registered `7e705aa`, results `e5d98cb`, CDO EVAL-001): H17a REJECT, **H17b SLOT2_CANDIDATE**. F-43, E064–E065, `reports/phase3_h17.md`.
- **Slot-2 file:** `submissions/ady_B3_h56_H17b_calv2.csv`, sha256 `a543ebb5…88c7ed`.
  - Built at `680663d`; all audit checks pass.
  - Only the 1,220 rows for 27/28 differ from B3; B3's file is byte-identical.
- **Tests:** 131 pass. New code is opt-in only (`young_ml`, `young_mf`, `young_days`), and the champion defaults are bit-identical.
- **D-1 CLOSED.** Core late-normal bias has different signs across folds: F1 −.0168, F3 −.0013, F2 +.0137. The pattern follows the calendar month (graveyard), not a horizon drift.
- **H18 killed on mechanism (F-44).** The late-Feb 27/28 drop is the onset of the Qəbələ spring trough, not a persistent level, so a short half-life for young trains is wrong.
- **H19 (a Qəbələ seasonal ratio) is a credible mechanism but untestable before the deadline.** There is no prior year for 2024, the 2025 regime confounds it, and 27/28 have no seasonal history. Judgement item for Toghrul.
- Not pushed, not merged.

### Next actions (Toghrul)
1. Upload `submissions/ady_B3_h56_H17b_calv2.csv` yourself if you want its public score.
2. Select the finals before 2026-11-30 15:00 Baku. Recommended: B3_h56 + B3_h56+H17b.
3. Decide on merging `exp/s-001-h17-young`. It is based on `exp/autonomous-march`.

## 2026-11-26 Sprint v4 (Builder Claude Code + CDO, branch `exp/v4-gbdt`)

- T004 REJECT (F-45, E066-E067): GBDT v2 level residual, mean3_warm 0.1060 / 0.1100 vs 0.1033.
- T005 REJECT (F-46, E068-E069): profile-only model, mean3_warm 0.1027 / 0.1029 vs 0.1033; F2 core significantly worse; level not held fixed in effect.
- Regime-recency pattern (F-47, a pattern, not a test): learned corrections gain on F3 and damage F2 core; see the Builder correction there about F1.
- Champion unchanged: B3_h56 + H17b, with B3_h56 as the hedge. No new CSV was built.

Open caveat (REPORT-004, item 6): `gbm.StackedGBM`'s window cache key omits the window end date, so a cache shared across folds (as in `scripts/run_phase2.py`) can give later folds windows truncated by an earlier cutoff. Not leakage. Old G_* ledger rows may be affected; not re-measured, `gbm.py` not edited.

## 2026-11-26 Sprint v5 (Builder Claude Code + CDO, branch `exp/v5-sprint`)
- Rejected by pre-registered rules: recency-weighted level ML (T007, A1-A5), normalised core profile (T008,
  B1-B3), robust 27/28 level and the season factor under its task rule (T009).
- **Candidate:** D1 = H17b + `season709="route"` (T010, Tier 2 / SLOT2). File and hashes: `reports/v5_t011.md`.
  Evidence for and against: `reports/v5_t010.md` section 4 and the decision memo.
- New code: `src/ady/{ml_v5,profile_v5,season,combine_v5}.py`; opt-in flags `young_loc`, `season709` on
  `b3_level_profile` (defaults bit-identical). Needs `scikit-learn` and `xgboost-cpu`, which are declared only
  in the uncommitted `pyproject.toml` / `uv.lock`.
- Nothing uploaded, selected, pushed or merged.

## 2026-11-26 Sprint v6 (AGY lead; CLAUDE_A and CLAUDE_B; ledger E084-E120)

Branches are stacked: `exp/v6-recursive` (T013, E084-E087, **only on that branch**), then
`v6-direct-horizon` → `v6-joint-glm` → `v6-count-ens` → `v6-pois-v2` → `v6-pois-refine` → `v6-loss-div` →
`v6-ramadan` → `v6-finalists` (final code; ledger E001-E083, E088-E120). Nothing pushed or merged.

**Public LB (from Toghrul, `LB_NOTES.md` §4, 26 Nov 10:45):** D1 0.12801, H17b 0.13452, B3_h56 0.13905. D1 and
H17b are the selected finals. No v6 file has a public score on record.

**What worked:** a Poisson LightGBM without the B3/D1 level, used only on the mature daily trains 731-734 (test
weight .605). Local WRMSE vs D1: mean3_warm .1020 → .0928; core late-horizon pooled .0787 → .0629; all-train
late-horizon pooled .1636 → .1579.

**What did not:** recursive and direct lag models (T013, T014; the short-horizon pull M3a survived), joint
log-ridge (T015), tree/loss/library variants (T018, T019: at best equal to Q1), Ramadan factors (T020).

**Read before trusting the gain**
- The train gate was designed after seeing per-train results on the same folds; folds were reused about 120 times.
- The F1 core gain appears only with LightGBM. XGBoost (ordinal and native categorical) and sklearn HGB do not
  reproduce it; the F3 core gain does replicate.
- F4 core is the one worse point for Q1 (.0655 vs .0598, not significant; F3: .0647).
- The private-score gain is not measured. Rough arithmetic: about -.006 if the fold gain transfers fully.

**Files (local, gitignored, not uploaded).** All: 8,014 rows, no value > 1.

| file | what it is | sha256 |
|---|---|---|
| `ady_B3_h56_H17b_S709_calv2.csv` (D1) | current best public | `9d9173010ee0f0c745ca0704c5f449983fa48afac6073c17bab1317fea30087f` |
| `ady_v6_Q1_poisson_gated.csv` | Q1 | `83568251939a6e9b051caeef8130197fcf4bddea30749ff43489db0489de8a15` |
| `ady_v6_F3_shallow_bag.csv` | ½ Q1 + ½ shallower trees on the core | `04248c43957b4c1c3162188fbc7e6d22d3d9b5772883cf1ced437fe928a3b621` |
| `ady_v6_F2_ens_ram27.csv` | core ensemble + Ramadan adjustment on 27/28 | `43cf7ef5597aee36f0faf061d9adcafcf1ece1608287e4de52845ccf6fb558c3` |

Build: `uv run python scripts/make_submission.py --q1 | --f3 | --f2` (no flag: the four earlier files). F3 and F2:
two fresh-process builds byte-identical, equal to T021's saved predictions (0.0), D2 and refit checks pass
(T022, commit `81131be`).

**Next actions (Toghrul; deadline 2026-11-30 15:00 Baku)**
1. Choose finals; see `reports/decision_memo.md`, v6 section.
2. Before any code review: commit `pyproject.toml` / `uv.lock` (`scikit-learn`, `xgboost-cpu` are declared only
   there) and decide what to merge.
