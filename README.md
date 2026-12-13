# ADY DataRace: Train Occupancy Forecasting

My individual entry for the **ADY DataRace** forecasting competition on datarace.ai (Nov 2026): predict train
occupancy for future trips, scored by weighted RMSE (lower is better).

## Approach

- **Leak-free temporal validation:** every fold trains on the past and scores on later dates only, with separate
  scenarios for trips that have history (warm) and new trips with none (cold-start).
- **Champion model:** a hierarchical route-and-calendar baseline (`B3_h56`: trip level × day-of-week/calendar factors
  with time decay, on a cleaned holiday calendar). Public leaderboard: 0.13905.
- **Challengers:** LightGBM/GBDT, Poisson GLMs, direct-horizon, count ensembles and others (`src/ady/`), each tested
  under pre-registered rules with date-clustered bootstrap confidence intervals. None beat the champion reliably, so
  it stayed. The full log of experiments is in `experiments/ledger.csv` and `reports/`.
- **Reproducibility:** pinned environment (`uv.lock`), 131+ pytest tests (`tests/`), and byte-identical submission
  files from a fresh clone (`reports/final_audit.md`).

## Layout

| Path | What it is |
|---|---|
| `src/ady/` | Data loading, calendar, validation, baselines and challenger models |
| `scripts/` | Experiment and submission entry points |
| `tests/` | pytest suite (`uv run pytest -q`) |
| `reports/` | Data audit, phase reports, decision memo and final audit |
| `experiments/ledger.csv` | One row per experiment with its scores |

## Notes

- Competition data is not included; put it in `data/raw/` to run.
- Built with AI coding agents under my direction (allowed by the organizers); I chose the hypotheses, the validation
  protocol and the final submissions.
