# Calendar v2 (final audit A-1): correction and same-calendar re-evaluation

## 1. Pre-registration (committed before any calendar-v2 model score)

### What changed (`src/ady/calendar.py`, `CALENDAR_VERSION = "v2"`; v1 kept frozen as `version="v1"`)
Every item was checked against the original official pages (sosial.gov.az production calendars 2024, 2025 and 2026, approved 2023-12-15, 2024-12-16 and 2025-12-11, all before the 2026-03-01 cutoff). Each item's source sentence was found verbatim in the downloaded page text:

| Item | Source sentence (excerpt) |
|---|---|
| 20 January is a holiday every year | "aşağıdakı günlər iş günü hesab edilmir: … 20 yanvar – Ümumxalq hüzn günü" (2024, 2025 and 2026 pages) |
| Rest days 2024-11-11 | "beşgünlük iş həftəsində 3,4,5 yanvar, 25 və 26 mart, 18 və 19 iyun, 11 noyabr tarixləri … istirahət günləridir" |
| Rest days 2025-01-03, 03-10, 06-16, 11-10, 11-11 | "beşgünlük iş həftəsində 3 yanvar, 10, 25 və 26 mart, 1 aprel, 9, 16 iyun, 10 və 11 noyabr tarixləri … istirahət günləridir" |
| Rest days 2026-03-09, 05-11 | "beşgünlük iş həftəsində 9, 25, 26, 27 və 30 mart, 11, 29 may, 10 noyabr tarixləri … istirahət günləridir" |
| Election day 2024-02-07 (non-working, not a holiday) | "2024-cü ilin 7 fevral tarixi növbədənkənar … Prezidenti seçkiləri günü elan edilmişdir ki, həmin gün iş günü hesab edilmir" |
| Election day 2025-01-29 (non-working, not a holiday) | "2025-ci ilin 29 yanvar tarixi Bələdiyyə seçkiləri günü elan edilmişdir ki, həmin gün iş günü hesab edilmir" |
| Working-day override 2024-01-07 (Sunday) | "beşgünlük iş həftəsində 7 yanvar tarixi iş günüdür" |
| **Not** encoded: 2024-12-23 | the 2024 page uses it only "rəsmi elan olunanadək şərti olaraq" as a placeholder; the election was held on 2025-01-29 |

- **Assumption:** five-day work week, unchanged from v1.
- **Effect on the calendar** (tested in `test_calendar_v2_*`):
  - nonwork/holiday flags change on exactly these 13 dates, plus the holiday flag on Saturday 2024-01-20;
  - day-types change on 48 dates in 2024-01 … 2026-06, because of new 3–4-day blocks and their pre_long/post_long neighbours;
  - 199 train trips and 80 test trips (27/28: 24, 731–734: 48, 709/710: 8) fall on changed dates.

### Decision on adopting the calendar (fixed now)
**v2 becomes the project calendar regardless of its validation score.** It encodes official pre-cutoff facts. Keeping v1 because it scored better would be a fold-driven choice of facts. **The champion model stays B3_h56**, now on calendar v2. v1 vs v2 scores are reported as information only (the calendar effect).

### Re-evaluation (protocol v3, unchanged folds, metric, weights and promotion rule)

| # | Config | Role |
|---|---|---|
| 1 | B3_h56 | v2 reference / champion |
| 2 | B3_h56_nohol (`holiday: False`) | **control**: its predictions don't use day-type, so v1 and v2 must be bit-identical |
| 3 | B3_h56 + H11 | candidate, vs v2 B3 |
| 4 | B5_route_m10_r50 | diagnostic, vs v2 B3 |
| 5 | B5_route_m10_r50 + H12 | 27/28 second-selection evidence, vs v2 B5_r50 and v2 B3 |

- **Not rerun:** H13 (rejected for a mechanism failure), H11b (needs its own pre-registration after this), GBM (rejected).
- **Calendar effect.** Each model is also scored on v1 in the same process, by swapping `baselines._CAL`. Reported: v2 − v1 per fold, trip bootstrap, and the share of predictions changed.
- **Bootstrap.** Paired trip bootstrap, candidate − matching base, both on v2. Negative = better. 2000 resamples, seed 0. 95% per fold. Main folds are bootstrapped on warm rows (the mean3_warm basis).
- **Multiplicity.** Bonferroni over the 2 candidates (H11, B5r50 + H12), so 97.5% on their primary targets:
  - H11: 709/710 pooled over F3/F2/F4, and the test-like subset;
  - B5r50 + H12: F4 27+28 and pooled CS-QZ.
- **Promotion rule (unchanged):**
  1. mean3_warm improves, with CI < 0 on ≥ 2 of F1/F3/F2 and none > 0;
  2. the cold-start gate holds;
  3. no significant guardrail damage;
  4. tests pass and a rerun is identical.
- **Ledger.** New rows only, tagged `"calendar": "v2"` in the config. E001–E046 are untouched and stay reproducible with `version="v1"` (test `test_calendar_v1_reproduces_historical_champion_score`).
