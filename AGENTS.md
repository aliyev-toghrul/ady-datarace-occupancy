# ADY occupancy forecasting: agent contract

Competition: DataRace "ADY – Qatar Doluluğunun Proqnozlaşdırılması". Deadline **2026-11-30 15:00 Asia/Baku**. Individual entry by Toghrul.

## Read first, in this order
1. `reports/handoff.md`: current state and the next actions.
2. `specs/competition_intelligence.md`: the rules, the metric and the open ambiguities. This is authoritative.
3. `specs/validation_protocol.md`: frozen folds and acceptance rule.

## Hard rules
- **Data confidentiality.** Files in `data/` belong to ADY and MSİM. Never commit or push them, never upload them, and never paste raw rows into prompts or external services. Agents inspect data **only through local scripts that print schemas and aggregates.**
- **Forecast origin is 2026-03-01.** No information dated after it (external data must be published before it). Never train on test rows. No hand edits to predictions.
- Every model must be reproducible from a clean run with fixed seeds: the private score must match within 0.002. Pin dependencies (`uv.lock`).
- Libraries need licences that permit commercial use. Declare each new dependency in `reports/current_state.md`.
- Compute budget: 4 CPU cores and 7 GB RAM locally. The rules cap compute at CPU or one 16 GB GPU and 16 GB of inference RAM.
- Use only `ady.metric.weighted_rmse` for scoring. Change folds only through a versioned entry in `validation_protocol.md`.
- Log every experiment in `experiments/ledger.csv` (one row each, including failures). Promote only under the acceptance rule. Public LB is never the promotion criterion.
- Open ambiguities A1–A9 live in the intelligence spec. Don't build on a blocked hypothesis until its ambiguity is resolved.

## Commands
```
uv sync                                                  # install the pinned env (Python 3.12)
uv run pytest -q                                         # metric and submission tests
uv run python -m ady.submission submissions/x.csv data/raw/test.csv   # format gate
```

## End of each session
Update `reports/handoff.md` with what was done, the best validated score, the champion, failures, risks, the next 3 actions and the exact resume commands.
