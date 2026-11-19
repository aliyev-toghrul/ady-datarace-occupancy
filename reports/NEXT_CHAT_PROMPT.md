# Prompt for a new chat (paste everything below the line)

---

Continue the ADY DataRace project in `~/Projects/ady-datarace` (local git only, branch `master`).

**Read first, in this order:**
1. `AGENTS.md` and `CLAUDE.md` (project rules: D2 row-independence, no post-cutoff info, no push, no submission without explicit approval)
2. `reports/decision_memo.md`: the current state, candidates, recommendation and pending decisions
3. `reports/handoff.md`: full history, champion table, resume commands
4. `reports/final_audit.md`, `reports/calendar_v2.md`, `reports/phase3_h11b.md`
5. `research/findings.md` (F-20…F-34) and `experiments/ledger.csv` (E047–E052 = calendar v2)

**Then:**
- Verify `git status` and `git log --oneline -5`. Expected HEAD is `b40862a` or later. Preserve my uncommitted `AGENTS.md`, `AGENTS.md.backup` and `prompts/`.
- Check `free -h` and running processes before any run.
- Run `uv run pytest -q`. Expect 94 passing.
- Send me a 5-line state summary.
- **Do not start any experiment.** Wait for my answers to the 3 decisions at the end of `reports/decision_memo.md`:
  - D3 question;
  - second final selection (B3 + H11b or B3 only);
  - final-audit and submission-file authorization.

**Standing rules:**
- Champion is B3_h56 on calendar v2 (mean3_warm 0.1033).
- Compare only runs on the same calendar version.
- No `/goal` for the top-3 outcome: it is a future result (deadline 2026-11-30 15:00 GMT+4), recorded in the docs only.
- Never submit, select finals, push, or send raw data anywhere without my separate explicit approval. Report immediately before and after any approved submission.
- Finish each bounded task, update `reports/handoff.md`, commit locally, and stop.
