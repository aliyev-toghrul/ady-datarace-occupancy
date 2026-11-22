# Final pre-submission audit (AGENTS.md §9): part 1, decision-independent items

2026-11-16, Claude Code. Read-only, except this report. No code, model or champion change. Nothing written to `data/` or to a submission file.

| § | Item | Status | Evidence |
|---|---|---|---|
| 5 | Metric | **PASS** | `tests/test_metric.py` reproduces the organizer example √0.5 to 1e-12. Weight = 1/n_segments; negatives score as 0; no upper cap. |
| 6 | Environment | **PASS** | `uv sync --locked` resolves 15 and checks 14 packages from `uv.lock`, with no drift. Versions: numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, lightgbm 4.7.0, tabulate 0.10.0, narwhals 2.28.0, pytest 9.2.0. All carry permissive licenses (BSD/MIT; see `current_state.md`). |
| 6 | Tests | **PASS** | `uv run pytest -q`: 63 passed. |
| 3 | D2 on the real test set | **PASS** (B3_h56, B3_h56 + H11) | In-memory dry run with train < 2026-03-01 ≤ test. Single-row predictions equal the batch at rows 0, 1234, 4000 and 8013. |
| — | Submission format | **PASS** (dry run, no file written) | `validate_submission` returns `[]` for both candidates (8,014 ids, finite, ≥ 0), and `['1 test ids missing']` on a deliberately broken copy. |
| 2 | **Information cutoff: calendar** | **RESOLVED 2026-11-16 (calendar v2, `d93ea87`)** | Finding A-1 below; re-evaluation in `reports/calendar_v2.md` |
| 1, 4 | Full code review of the prediction path; per-fold temporal reconstruction for the final model | **PENDING** | These depend on which final model(s) Toghrul selects (H11 decision, 27/28 decision). |

## Finding A-1: two 2026 weekend-transfer rest days are missing (test period)
- **Source.** Official 2026 production calendar, sosial.gov.az, approved by Collegium decision 3-17/3-5-31/2025 on **2025-12-11**, before the cutoff. It lists, for the five-day week, *"9, 25, 26, 27 və 30 mart, 11, 29 may … istirahət günləridir"*.
- **Code.** `src/ady/calendar.py` `COMPENSATORY[2026]` has 03-25, 03-26, 03-27, 03-30 and 05-29, but **not 03-09 or 05-11**. `calendar_table()` gives both days `nonwork=False`, `daytype=normal`.
- **Effect.**
  - Sat 7 – Mon 9 March 2026 (public window) and Sat 9 – Mon 11 May 2026 (private window) are real 3-day non-working blocks, but the model treats them as an ordinary weekend plus a Monday.
  - Every test trip on 6–10 March and 8–12 May gets the wrong `daytype`, which feeds the B3/B5 direction × daytype factor.
- **History is probably affected the same way.** 8 March 2025 was a Saturday, so 10 March 2025 was probably a rest day. 15 June 2025 was a Sunday, so 16 June 2025 probably was too. Both are coded as workdays. They are **unverified**: check the 2024 and 2025 official calendars before encoding them.
- **Proposed fix.** A general, official-source rule (D1-compatible), not a test-specific edit:
  1. Add the verified transfer days (2026-03-09, 2026-05-11, plus 2024/2025 equivalents once verified) to `COMPENSATORY`.
  2. Re-run the protocol, since the champion's inputs change.

  **Needs Toghrul's approval**: it changes the champion's calendar input.

## Not covered here
- Final model choice.
- Building the submission file.
- Any submission.

All three wait for Toghrul.

## A-1 extended: 2024/2025 calendars checked (official sosial.gov.az pages, approved 2023-12-15 and 2024-12-16)

Five-day-week rest days listed officially. ✗ = not encoded as `nonwork` in `calendar.py`:

| Year | Official rest days (holiday ∩ weekend transfers, etc.) | Missing in code |
|---|---|---|
| 2024 | 3, 4, 5 Jan; 25, 26 Mar; 18, 19 Jun; 11 Nov. Also 7 Feb (early presidential election, non-working) | ✗ 2024-11-11, ✗ 2024-02-07 |
| 2025 | 3 Jan; 10, 25, 26 Mar; 1 Apr; 9, 16 Jun; 10, 11 Nov. Also 29 Jan (municipal elections, non-working) | ✗ 2025-01-03, ✗ 2025-03-10, ✗ 2025-06-16, ✗ 2025-11-10, ✗ 2025-11-11, ✗ 2025-01-29 |
| 2026 | 9, 25, 26, 27, 30 Mar; 11, 29 May (test period) | ✗ **2026-03-09**, ✗ **2026-05-11** |

- **20 January (National Mourning Day).** The page extraction lists it with the holidays, but whether it is a *non-working* day is **unverified**: the extraction mixed tables, so read the original page before encoding it. It is not encoded now.
- **Election days.** These are one-off decisions (CEC), not calendar rules. They are eligible as historical facts for the training years. They don't affect the test.
- **Effect.**
  - In the training history, these days are coded `normal`, so the B3 direction × daytype factor learns from mislabelled days.
  - The two 2026 days mislabel two test-period long weekends: 7–9 March (public window) and 9–11 May (private window).
- **Fix (needs approval).** Add the verified dates to `COMPENSATORY`, plus the two election days as a separate one-off list. Then re-run the champion and the candidates under protocol v3, since every model's calendar input changes.

## A-1 verified and resolved (2026-11-16)
- **Verified against the original pages.** Downloaded locally, then read from the raw page text rather than an extracted summary. Each date's sentence is quoted in `reports/calendar_v2.md` §1.
- **20 January is confirmed.** It is in every year's "iş günü hesab edilmir" list: "20 yanvar – Ümumxalq hüzn günü". This supersedes the "unverified" note above.
- **Also found:** 2024-01-07 (Sunday) was an official working day. Encoded as an override.
- **2024-12-23** was only a provisional placeholder. Not encoded.
- **Implemented as calendar v2.** v1 is frozen and reproduces the historical scores; the test checks E008 F1.
- **Re-evaluation.** Champion B3_h56 v2: mean3_warm 0.1033 (v1: 0.1042). No verdict changed.

# Final audit part 2: chosen candidates (2026-11-22, Claude Code)

Authorized by Toghrul on 2026-11-22 ("final audit et ... submit edərəm özüm"). Candidates follow the decision memo: **B3_h56** (primary) and **B3_h56 + H11b** (second selection, Toghrul's risk call), both on calendar v2. Build script: `scripts/make_submission.py` (commit `1e6127c`). Nothing was uploaded or submitted by an agent.

| § | Item | Status | Evidence |
|---|---|---|---|
| 1 | Code review of the prediction path | **PASS** | B3: `baselines.b3_level_profile` (`_trip_table`, `_factor`, `_hier`, `_decay`, `_row_cal`). H11b: `route_prior.b5_route_prior` → `_trip_levels(regime=True)`, `level_table(regime_glob="raw")`, `regime.regime_ratio`/`in_regime`. Every table is computed from `hist`; `rows` are only merged on their own `train_n`/`dow`/`direction`/`daytype`/station keys. No `rows` aggregation, no labels, no randomness, no I/O besides `data/raw`. Unknown keys fall back to 1.0 / the network level, and none occur on test (0 unseen trains, 0 dates outside the calendar). The `in_regime` row multiplier never fires on test (Mar–Jun 2026 lies outside Apr–Nov 2025). |
| 2 | Information cutoff | **PASS** | Train ends 2026-02-28, test starts 2026-03-01 (asserted in the script). The only external source is the official calendar (approved 2023-12-15, 2024-12-16, 2025-12-11; see `calendar_v2.md`). |
| 3 | D2 on the real test set | **PASS** (both) | Shuffled order, random 50% subset, 20 single rows (first, last, 18 seeded): all bit-identical to the full batch. `occupancy` absent from test. |
| 4 | Temporal reconstruction per fold | **PASS** | All 11 folds/scenarios: hist max < cutoff ≤ val min, no shared ids (F1, F3, F2, F4, CSR, CS-QZ ×3, CS-QB ×3). Level, day-of-week, daytype, profile and ρ are all built inside the predictor from that hist. |
| 5 | Metric | **PASS** (part 1) | Unchanged. |
| 6 | Reproducibility | **PASS** | Tests: `uv run pytest -q` → 94 passed. Fresh `git clone` + `uv sync --locked` + `make_submission.py` gives **byte-identical** files. SHA-256: B3_h56 `3190e8c4…a58cd`, B3_h56+H11b `8d2c0863…e16f7`. Deterministic rerun equal. Model has no seeds (closed form). |
| 7 | Inference resources | **PASS** | CPU only, ~7 s for both models plus checks, peak RSS ~105 MB (limit 16 GB). |
| 8 | Submission format | **PASS** | `validate_submission` = [] in memory and after CSV read-back. 8,014 ids, columns `id,occupancy`, finite, ≥ 0 (min 0.0328, max 1.0424; not capped at 1). |
| 9 | Rules / licences | **PASS** | No manual or test-specific edits, no cross-row features, no post-cutoff data, no network or paid calls in inference. Permissive licences (part 1). AI-assisted development is permitted per the organizer clarification (D3). |
| 10 | Code-review readiness | **PASS** | Inference path = the two functions above, plus `make_submission.py`; environment from `uv.lock`; sources cited in `calendar.py`. Toghrul should be able to explain level × day-of-week × daytype × segment profile, and ρ. |
| 11 | Artifact hygiene | **PASS** | `data/` and `submissions/*.csv` are gitignored; tracked CSVs are only experiment ledgers; no git remote. |

**Final audit: complete for both candidates.**

- H11b changes only the 450 test rows of 709/710 (mean 0.514 → 0.553, ρ = 0.721). All other rows are bit-identical to B3.
- Platform counters (0/5 daily, 0/100 total) were last seen on 2026-11-16; Toghrul should check them before uploading.
