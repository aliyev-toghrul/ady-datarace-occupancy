# ADY DataRace: decision memo (2026-11-16, updated 2026-11-19, 2026-11-23)

> **2026-11-23 update: Public LB.** B3_h56 scored **0.13905** and B3+H11b **0.14428** (lower is better). H11b is **discarded** as a final: it only changes 709/710, and the public window says the change hurts. **B3_h56 is the sole champion.** Its local F1_early (0.1380) matches the public score, so F1_early and F1_hol are the right local proxies for the public window. The second final slot is open for a challenger that passes protocol v3. See handoff §2026-11-23.
>
> **Sprint (same day):** H15a, H15b, H5 and half-life 42/70 were all tested under pre-registered rules (E057–E062). None passed, so no challenger exists. The second slot is effectively a choice between leaving it empty and keeping H11b as a hedge, and the public LB argues against H11b. Note that with 0/2 selected, the platform defaults to both uploaded files.

Read-only synthesis. The repo is at `b40862a` on `master`. The only uncommitted changes are Toghrul's own (`AGENTS.md`, `AGENTS.md.backup`, `prompts/`). Nothing has been submitted. The deadline is **2026-11-30 15:00 GMT+4**, and results are published on 2026-12-01.

## 1. Verified state
- **Champion:** B3_h56 on **calendar v2**, mean3_warm **0.1033** (ledger E047).
- **H11b** (709/710 regime correction with the network prior left on the raw scale): mean3_warm 0.1012 (E052). **INCONCLUSIVE, exploratory, post hoc.** Non-709/710 predictions are bit-identical to B3.
- **B5_route_m10_r50 + H12:** mean3_warm 0.1032 (E051). Not promoted.
- **Tests:** 94 passed at `b40862a`.
- **Submission counters:** daily 0/5 and total 0/100, from Toghrul's screenshot only. Not independently verifiable.
- **Official page** (live check): end 30.11.2026 15:00, Weighted RMSE, 416 participants. The rules, discussions and leaderboard tabs need a login. The two-final-selection rule comes from the local copy `~/INFO_datarace.md` line 155: if no selection is made, the 2 best public-LB submissions are used.

## 2. Candidates (calendar v2)

| | B3_h56 | B3 + H11b | B5_r50 + H12 |
|---|---|---|---|
| mean3_warm | 0.1033 | 0.1012 | 0.1032 |
| F1 / F3 / F2-warm | 0.1226 / 0.0908 / 0.0964 | 0.1226 / 0.0878 / 0.0931 | 0.1224 / 0.0892 / 0.0981 |
| F4 / F4 27+28 | 0.1604 / 0.2562 | 0.1589 / 0.2562 | 0.1468 / 0.2284 |
| CS-QZ / CS-QB | 0.0789 / 0.2633 | same as B3 | 0.0792 / 0.2703 |
| CI vs B3 | — | F3 −0.0061…+0.0002; F2 −0.0092…+0.0029. Neither is entirely below 0 | F4 27+28 ✓; F2-warm ✗, CS-QB-03 ✗, CS-QB-11 ✗ |
| Guardrail damage | — | none (only 709/710 rows change) | yes |
| Mechanism | — | organizer-documented 709/710 regime, ρ ≈ 0.72, stable across cutoffs | 27/28 level + day-of-week pooling. Blurs the Saturday/Sunday peaks |
| Test exposure | — | 709/710 only (~9% of trip weight). Mean prediction 0.513 → 0.553 | 27/28 (~30%) plus other trains |
| Role | **primary** | **possible 2nd selection** (Toghrul's risk call) | not recommended |

## 3. Recommendation
- **Primary: B3_h56 (calendar v2).**
- **Possible second: B3 + H11b.**
  - For: a localized, documented mechanism; at the test cutoff, 39% of the 709/710 level weight is regime-depressed (F-30).
  - Against: no fold-level significance, and it is post hoc.
  - Hedge value: the two selections differ only on 709/710.
- **B5_r50 + H12: no.** Its 27/28 gain rests on about 56 F4 trips and comes with significant F2/CS-QB losses.

## 4. Remaining work, in order
1. **D3: AI-assisted coding permission.** RESOLVED 2026-11-20 by a user-confirmed organizer clarification (see `specs/competition_intelligence.md` D3). The notes below are kept for history.
   - The rules ban "kənar kömək" (external help; INFO line 163) without defining it.
   - The LLM rules (lines 145–146) cover only predictions and features.
   - "orijinal model … şəxsən hazırladığı" (line 139).
   - The discussion thread "Süni intellektdən istifadə" has no replies.
   - Draft question (not sent): *"Is using an AI coding assistant to write/debug model code considered 'kənar kömək'? Predictions come entirely from my own local reproducible statistical model; no LLM generates predictions or features, and no data leaves my machine. Should I disclose it in the code review?"*
2. **Model decision:** second selection H11b, or B3 only.
3. **Final audit** (`reports/final_audit.md` against AGENTS.md §9), limited to the chosen model(s):
   - **PASS:** metric, environment, calendar/information cutoff (v2).
   - **Stale:**
     - the test.csv D2/format dry run was done on calendar v1 for B3 and H11. Redo it on v2 for B3 and B3+H11b (seconds);
     - the "63 passed" line is out of date.
   - **PENDING:**
     - §1 code review of the prediction path (`baselines.b3_level_profile`, `calendar`, `regime`, the `route_prior` `regime_glob` path);
     - §4 per-fold temporal reconstruction;
     - §6 clean-environment reproducibility.
4. **Build the submission file:** only after the audit plus explicit authorization, validated with `validate_submission`. **Submitting and selecting finals each need separate explicit approval.**

## 5. Optimization options
1. **No further experiment (recommended).** The bottlenecks are structural: 49–64 trips of 709/710 per fold, and only 1 month of F4 for 27/28.
2. **A fixed, untuned combination diagnostic:** near-zero expected value, because B3 and H11b differ only on 709/710. Combination weights overfit short validation sets (Hibon & Evgeniou 2005; Wang et al. 2023).
3. **No new 27/28 hypotheses.** H12 and H13 used up F4 as evidence.

## 6. Evidence
- `reports/handoff.md`, `calendar_v2.md`, `phase3_h11.md`, `phase3_h11b.md`, `phase3_exp2.md`, `final_audit.md`
- `research/findings.md` F-20…F-34
- `experiments/ledger.csv` E047–E052
- `specs/validation_protocol.md`, `specs/competition_intelligence.md` (D1–D4)
- `~/INFO_datarace.md`
- Official page: https://www.datarace.ai/az/competitions/f0a65239-6770-4417-822f-5933fa173288

## Decisions for Toghrul
1. ~~Send the D3 question?~~ Resolved 2026-11-20 (user-confirmed organizer clarification).
2. Second selection: B3 + H11b, or B3 only?
3. Authorize the final audit and the submission-file build for the chosen model(s)?

## 2026-11-23 evening update: H17b is the slot-2 candidate (lab sprint, EVAL-001)
- **H17b** = B3_h56 with its own level (ml = 0) and its own dow contrast (mf = 1), only for young (≤ 120 d) daily-service trains, which at test means 27/28 only.
  - F4 27/28: 0.2562 → 0.2131 (97.5% CI −.0705..−.0224; date-clustered −.0784..−.0200).
  - CSR and CSQZ_pool improve. No CS-QZ scenario is significantly worse.
  - F1/F3/F2, CS-QB, core and 709/710 are bit-identical to B3, so it can't be promoted, but as a hedge it is clean.
- **Test exposure:** 27/28 rows only (1,220 rows, ~30% of trip weight). Weekday mean 0.159 → 0.098, weekend 0.423 → 0.419.
- **File:** `submissions/ady_B3_h56_H17b_calv2.csv`, sha256 `a543ebb54ad5749a69eeb121d1e8028819e54b3f971b2012012ca21db188c7ed`.
  - Built by `scripts/make_submission.py` at `680663d`. D2, format and determinism all pass, and two builds are byte-identical.
  - B3's file is unchanged (`3190e8c4…`).
- **Recommended finals: B3_h56 + B3_h56+H17b** (H11b discarded after the public LB). It is a different bet from slot 1 on B3's most exposed assumption, the 27/28 weekday level.
- **Toghrul uploads and selects.** Nothing has been uploaded. Details: `reports/phase3_h17.md`, F-43, E064–E065.

## 2026-11-26: D1 (H17b + Qəbələ season) built as a second-slot option (Sprint v5, EVAL-010)
- **File:** `submissions/ady_B3_h56_H17b_S709_calv2.csv`, sha256 `9d917301…`. Audit: `reports/v5_t011.md`. Not uploaded.
- **Difference from H17b:** 709/710 only (450 rows). Mean prediction public .534 → .432, private .500 → .532.
- **For:** mean3_warm .1033 → .1020; F1_early .1381 → .1181 (99% CI below 0); no warm or core CI above 0.
- **Against:** misses Tier 1; failed its own task rule (F2_709 CI spans 0); F1 709/710 April-June 2025
  significantly worse (.2076 → .2598, reduced-trainset months); F1_late .1117 → .1262 (point). The gain rests
  largely on March 2025, and the May-June 2026 increase has no clean fold evidence.
- **CDO recommendation (Toghrul decides):** finals = H17b (public 0.13452) + D1, replacing B3_h56 as the second
  selection. D1 has no public score.

## 2026-11-26: Sprint v6 finalists (Q1, F3, F2)

| local WRMSE | D1 | Q1 | **F3** | F2 |
|---|--:|--:|--:|--:|
| mean3_warm | .1020 | .0928 | .0928 | .0927 |
| F1_early | .1181 | .1172 | .1171 | .1171 |
| late-horizon pooled, Ramadan rows removed | .1533 | .1473 | .1471 | .1473 |
| core late-horizon pooled | .0787 | .0629 | .0625 | .0629 |
| F4_all | .1370 | .1366 | .1364 | .1282 |
| F4 27/28 | .2131 | .2113 | .2113 | .1948 |

- **Q1 and F3 are the same model within noise** (test private RMS difference .005). F3 has no interval worse than
  Q1; either is fine. Do not choose between them by public score.
- **F2 adds a bet on 27/28** (30% of metric weight). Mar 1-19 mean .180 → .099 rests on one stretch (Feb 18-28
  2026) that also suggested the idea. Every later 27/28 mean rises by about .02 (Apr .173 → .193, Jun .185 → .205),
  private rows included, and **no fold tests that part**. A public score mixes both effects and cannot validate it.
- **Recommended finals: F3 + D1** (replacing H17b). F3 carries the local gain on 731-734; D1 has the best public
  score and does not depend on the new model.
- **What that pair does not hedge:** both use the same 709/710 season factor and nearly the same 27/28 values
  (they differ only by the short-horizon pull, which touches no private row). D1 vs F3 hedges the core model only.
  To also hedge the season factor on 709/710, take F3 + H17b instead and give up D1's better public record.
- F2 only as an explicit decision to take the 27/28 bet.
- Selection is Toghrul's. Nothing was uploaded or selected by an agent.
