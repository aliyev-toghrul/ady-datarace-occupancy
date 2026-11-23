# Prompt for a new chat (paste everything below the line)

---

Continue the ADY DataRace project in `~/Projects/ady-datarace` (local git only). Deadline **2026-11-30 15:00 Asia/Baku**.

**Read first, in this order:**
1. `CLAUDE.md` → `AGENTS.md` (rules: D2 row-independence, no post-cutoff info, data stays local and aggregates only, no push, no upload).
2. `reports/handoff.md`: read the last section ("2026-11-23: H14 blend experiment") first, then the champion table.
3. `reports/decision_memo.md` (candidates) and `reports/phase3_h14.md` (latest experiment).
4. `experiments/ledger.csv` E047–E056 (calendar v2) and `research/findings.md` F-30…F-36.

**State at handoff (2026-11-23 04:20 Baku):**
- Champion **B3_h56** (calendar v2, mean3_warm 0.1033). Possible second final **B3_h56 + H11b** (0.1012, INCONCLUSIVE, Toghrul's risk call).
- Both submission files are built and audited (`submissions/`, gitignored). **Not uploaded.** Toghrul uploads and selects finals himself.
- H14 (B3 + residual-GBM blend, α = 0.5, age gate) ran: INCONCLUSIVE, 0.1017, F1 core significantly worse. Not a candidate.
- Work is on branch `exp/h14-blend`, not yet merged to `master`. Toghrul's uncommitted `AGENTS.md`, `AGENTS.md.backup`, `prompts/` and `docs/` must stay untouched and unstaged.
- Tests: `uv run pytest -q` → 98 passed.

**First steps:**
- `git status`, `git branch`, `git log --oneline -5`. Expected HEAD is on `exp/h14-blend`, with master at `3bc39b0`.
- `free -h` before any run (8 GB machine, 2 LightGBM threads).
- `uv run pytest -q` → expect 98.
- Send a 5-line state summary, then **wait**. Don't start an experiment without explicit approval. The decision memo recommends no further experiments.

**Open decisions for Toghrul:** (1) merge or drop `exp/h14-blend`; (2) after uploading, record the public scores in `reports/handoff.md`; (3) final selections.

**Standing rules:** never submit, select finals, push or send data without explicit approval in that turn. Don't re-propose ideas already rejected in the ledger: B5 route prior, raw/residual GBM, H12, H13, H14, Novruz flags (calendar v2 already has the 2024–26 blocks). Finish each bounded task, update `reports/handoff.md`, commit locally, and stop.
