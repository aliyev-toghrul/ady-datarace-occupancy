# Current state (2026-11-16, Phase 3 exp 2 done)

Phases 1 and 2 and Phase 3 exp 1 (route-aware level prior) and exp 2 (H12 route-pooled day-of-week factor) are complete. Neither was promoted. Champion **B3_h56** is unchanged: mean3_warm 0.1042, CS_pool 0.1083 (validation only). No challenger passed protocol v3. See `handoff.md` and `reports/phase2.md`. No submissions made, and no ensembling started. Next: Toghrul's decision on the 27/28 level assumption, and H13/H11. Both await approval.

Declared dependencies (all permit commercial use): numpy (BSD), pandas (BSD), scipy (BSD, a LightGBM dependency), lightgbm 4.7.0 (MIT), narwhals (MIT, transitive), tabulate (MIT, used only for the markdown reports), pytest (MIT, dev only). External data: the official AZ production calendars 2024–2026 (sosial.gov.az) and the recurring school breaks (edu.gov.az), all published before 2026-03-01. The Sep-15 school-year restart used for `school_summer` is INFERRED, not verified.
