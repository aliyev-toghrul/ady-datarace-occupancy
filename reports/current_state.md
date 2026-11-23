# Current state (2026-11-23, H14 blend INCONCLUSIVE; champion unchanged)

Phases 1 and 2 and Phase 3 exp 1 (route-aware level prior) exp 2 (H12 route-pooled day-of-week factor) H13 (direction-preserving weekday/weekend pooling) and H11 (709/710 regime: INCONCLUSIVE, strong positive lean, mean3_warm 0.1022) are complete. None was promoted. Champion **B3_h56** is unchanged, now on calendar v2: mean3_warm 0.1033 (v1: 0.1042). Validation only. No challenger passed protocol v3. See `handoff.md` and `reports/phase2.md`. No submissions made, and no ensembling started. Calendar v2 (audit A-1) is applied and re-evaluated, with no verdict changed. H11b (exploratory, side effects removed) is INCONCLUSIVE, mean3_warm 0.1012. Next: Toghrul's judgement on the 709/710 regime (keep B3 or B3 + H11b as a final selection); 27/28 deferred.

Declared dependencies (all permit commercial use): numpy (BSD), pandas (BSD), scipy (BSD, a LightGBM dependency), lightgbm 4.7.0 (MIT), narwhals (MIT, transitive), tabulate (MIT, used only for the markdown reports), pytest (MIT, dev only). External data: the official AZ production calendars 2024–2026 (sosial.gov.az) and the recurring school breaks (edu.gov.az), all published before 2026-03-01. The Sep-15 school-year restart used for `school_summer` is INFERRED, not verified.

2026-11-20: H12 independently reviewed by Codex. Four documentation corrections were made (F-35, E053 exploratory). No verdict or champion changed.

2026-11-23: H14 (fixed 0.5 B3 + residual-GBM blend, age-gated) INCONCLUSIVE, mean3_warm 0.1017 (E055, F-36). Champion and finals plan unchanged: upload B3_h56 and B3_h56+H11b. No new dependency.
