"""Score baseline configs on all folds -> reports/baselines.md + experiments/ledger.csv rows.

Usage: uv run python scripts/run_baselines.py   (deterministic; no randomness except seeded bootstrap)
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ady.baselines import MODELS, _CAL
from ady.data import load
from ady.validation import FOLDS, breakdown, score, split, trip_bootstrap_diff

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "v2"
CONFIGS = [
    ("B0", "B0", {}),
    ("B1", "B1", {"m": 10}),
    ("B1d", "B1", {"m": 10, "daily_only": True}),
    ("B2_h28", "B2", {"half_life": 28}),
    ("B2_h56", "B2", {"half_life": 56}),
    ("B2_h112", "B2", {"half_life": 112}),
    ("B2_h56_nodow", "B2", {"half_life": 56, "dow": False}),
    ("B3_h56", "B3", {"half_life": 56}),
    ("B3_h112", "B3", {"half_life": 112}),
    ("B3_h56_nohol", "B3", {"half_life": 56, "holiday": False}),
    ("B3_h56_ml2", "B3", {"half_life": 56, "m_level": 2}),
    ("B3_h56_ml0", "B3", {"half_life": 56, "m_level": 0}),
    ("B3_h56_nohol_r709", "B3", {"half_life": 56, "holiday": False, "drop_reduced_709": True}),
]
SELECT_FOLDS = ("F1", "F3", "F2")  # F4 is a 1-month diagnostic, reported but not averaged


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    results, preds = {}, {}
    for name, model, cfg in CONFIGS:
        t0 = time.perf_counter()
        res = {}
        for f in FOLDS:
            hist, val = split(df, f)
            p = MODELS[model](hist, val, f.cutoff, cfg)
            assert len(p) == len(val) and np.isfinite(p).all(), name
            p = np.clip(p, 0, None)  # general nonnegativity rule (D1); no upper cap
            preds[(name, f.name)] = p
            for k, v in score(val, p, f.cutoff, set(hist.train_n)).items():
                res[f"{f.name}_{k}"] = v
        res["mean3"] = float(np.mean([res[f"{n}_all"] for n in SELECT_FOLDS]))
        res["mean3_warm"] = float(np.mean([res[f"{n}_warm"] for n in SELECT_FOLDS]))
        res["runtime_s"] = time.perf_counter() - t0
        results[name] = (model, cfg, res)
        print(f"{name:14s} " + " ".join(f"{f.name}={res[f.name + '_all']:.4f}" for f in FOLDS) + f" mean3={res['mean3']:.4f} ({res['runtime_s']:.1f}s)")
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    tab = pd.DataFrame({n: r for n, (_, _, r) in results.items()}).T
    best = tab.mean3_warm.idxmin()
    L = ["# Baseline results (protocol v2)", "",
         f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `scripts/run_baselines.py` at git `{sha}`. Peak RSS {peak_mb:.0f} MB.",
         "Scored population: test trains only (27, 28, 709, 710, 731-734). early = first 46 days after cutoff (public-like), late = rest (private-like).", "",
         tab[[c for c in tab.columns if not c.endswith(("_early", "_late"))]].round(4).to_markdown(), "", "### Early (public-like) vs late (private-like) horizon", "", tab[[c for c in tab.columns if c.endswith(("_early", "_late"))]].round(4).to_markdown(), "", f"Selection score = mean of warm-start WRMSE over F1, F3, F2 (equal weights; see validation_protocol v2). Best: **{best}**", ""]

    L += ["## Paired trip-level bootstrap (1000 resamples): best minus reference, 95% CI", ""]
    for ref in ["B1", "B2_h56"]:
        for f in FOLDS:
            _, val = split(df, f)
            lo, hi = trip_bootstrap_diff(val, preds[(best, f.name)], preds[(ref, f.name)])
            L.append(f"- {best} − {ref} on {f.name}: [{lo:+.4f}, {hi:+.4f}]")
    L.append("")

    for f in FOLDS:
        _, val = split(df, f)
        val = val.assign(daytype=_CAL.daytype.reindex(val.trip_date).to_numpy())
        p = preds[(best, f.name)]
        L += [f"## {f.name} ({f.cutoff} → {f.end}) breakdown for {best}", "",
              breakdown(val, p, "train_n").round(4).to_markdown(), "",
              breakdown(val, p, "daytype").round(4).to_markdown(), ""]
    (ROOT / "reports" / "baselines.md").write_text("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    with ledger.open() as fh:
        header = next(csv.reader(fh))
        existing = sum(1 for _ in fh)
    with ledger.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        for i, (name, (model, cfg, r)) in enumerate(results.items(), start=existing + 1):
            row = {"exp_id": f"E{i:03d}_{name}", "date": dt.date.today().isoformat(), "agent": "claude-code",
                   "hypothesis_id": "baseline", "git_sha": sha, "model": model, "config": json.dumps(cfg),
                   "protocol_version": PROTOCOL, "seed": 0, "runtime_s": round(r["runtime_s"], 2),
                   "peak_rss_mb": round(peak_mb), "decision": "champion" if name == best else "reference", "notes": ""}
            row |= {k: round(v, 5) for k, v in r.items() if k not in ("runtime_s",)}
            w.writerow({k: row.get(k, "") for k in header})
    print(f"best={best}; wrote reports/baselines.md and {len(results)} ledger rows")


if __name__ == "__main__":
    main()
