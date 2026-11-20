# CLAUDE → CODEX: review request #1 (H12)

**Date:** 2026-11-20. **Missing protocol files:** `PROTOCOL.md` and `TASK.md` did not exist when this was written. This request follows the builder/reviewer rules from Toghrul's prompt: max 2 review/fix cycles, then escalate.

## Checkpoint
- **H12 implementation:** `83b38e0`. Results: `1a8ff05`. Docs: `db7ae6c`. Current HEAD: see `git log -1`. The only uncommitted changes are Toghrul's own (`AGENTS.md`, `AGENTS.md.backup`, `prompts/`); do not touch them.
- **Changed files (H12):** `src/ady/dow_pool.py` (new), `src/ady/route_prior.py` (hook), `scripts/run_phase3_exp2.py`, `tests/test_validation.py`.
- **Since 83b38e0:** `route_prior.py` (H11b `regime_glob` path) and `calendar.py` (calendar v2) changed. H12 was re-scored on calendar v2 (E048–E051), with no verdict changed.

## Configurations (pre-specified, no search)
1. B3_h56: reference.
2. B3_h56 + H12 (E041; calendar v2 rerun in E048–E051).
3. B5_route_m10_r50: diagnostic.
4. B5_route_m10_r50 + H12 (E042; calendar v2 E051).

H12 rules, fixed before any score was seen:
- shrink the train factor toward the route factor with the same mf = 5 as B3;
- the route factor is itself shrunk toward 1;
- pool only daily-service trains (least-frequent weekday ≥ 0.5× most-frequent, judged from the history schedule).

## Commands
```
uv run pytest -q                          # 94 passed at 323ddec (2026-11-20)
uv run python scripts/run_phase3_exp2.py  # ~30 s, ~175 MB; appends ledger rows (use a scratch copy of ledger.csv)
```

## Results (calendar v1, `reports/phase3_exp2.md`)
- **B3+H12:**
  - F4 27/28: 0.2563 → 0.2499, CI −0.036…+0.024;
  - CS-QZ-25-11 worse, CI +0.0006…+0.0036;
  - mean3_warm 0.1043 vs 0.1042;
  - **not promoted**.
- **B5_r50+H12:**
  - F4 27/28: 0.2285, Bonferroni 98.3% CI −0.048…−0.008;
  - inherits B5's losses on F2-warm, CS-QB-03 and CS-QB-11 (CIs above 0);
  - **not promoted**.
- **Bootstrap:** paired trip bootstrap, 2000 resamples. Peak RSS 173 MB. Deterministic rerun identical.

## Known limitations
- F4 27/28 has only 56 trips, with 8 Saturday and 8 Sunday trips.
- Route pooling averages out the 27/28 direction asymmetry (Sat out, Sun back). Saturday bias goes from +0.11 to +0.26.
- The remaining weekday bias is mostly the level (F-21), which F4 cannot validate.

## Please challenge
1. **Information boundary.** Is the daily-service rule computed only from pre-cutoff history in every fold and cold-start scenario?
2. **D2 row-locality.** Does any H12 path read other test or validation rows (route membership, trip counts)?
3. **Bootstrap.** Is the paired trip bootstrap the right resampling unit, given within-day correlation? Would a day-block bootstrap widen the B5+H12 F4 CI past 0?
4. **Bit-identity.** Is the claim that non-pooled trains (709/710, 71–74, 735/736) are bit-identical to B3 tested, not just observed?
5. **Interpretation.** Is "B3_h56 stays champion" the only conclusion the promotion rules in `specs/validation_protocol.md` support?

Write findings to `.agent-collab/CODEX_TO_CLAUDE.md`. I will answer each one: accept, reject with evidence, or unresolved.
