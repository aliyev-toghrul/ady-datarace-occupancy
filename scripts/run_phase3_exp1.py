"""Phase 3, experiment 1: route-aware level prior (B5 / H9) vs the champion B3_h56.

Usage: uv run python scripts/run_phase3_exp1.py
Writes reports/phase3_exp1.md and appends one ledger row per challenger. Deterministic, ~1 min.
Primary candidate (declared before the run): B5_route_eb. The others are a sensitivity grid.
"""

from __future__ import annotations

import datetime as dt
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase2 as p2  # noqa: E402  (shared run/score helpers, unchanged)

from ady.baselines import MODELS  # noqa: E402
from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.route_prior import b5_route_prior, level_table  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, FOLDS, Fold, QB, QZ, breakdown, split, trip_bootstrap_diff  # noqa: E402

MODELS["B5"] = b5_route_prior
REF, PRIMARY = "B3_h56", "B5_route_eb"
H = {"half_life": 56}
CONFIGS = [  # (name, cfg)
    ("B3_h56", None),
    ("B5_glob_eb", H | {"prior": "global", "m_level": "eb"}),                        # strength only
    ("B5_route_m10", H | {"prior": "route", "m_level": 10, "m_route": 10}),          # target only
    ("B5_route_m10_r50", H | {"prior": "route", "m_level": 10, "m_route": 50}),
    ("B5_route_m5_r10", H | {"prior": "route", "m_level": 5, "m_route": 10}),
    ("B5_route_m2_r10", H | {"prior": "route", "m_level": 2, "m_route": 10}),
    ("B5_route_eb", H | {"prior": "route", "m_level": "eb", "m_route": "eb"}),      # PRIMARY
    ("B5_route_ebl", H | {"prior": "route", "m_level": "eb", "m_route": "eb", "sigma2_local": True}),
    # post-hoc (added after the first run): strength calibrated by a pre-cutoff backtest
    ("B5_glob_bt", H | {"prior": "global", "m_level": "bt"}),
    ("B5_route_bt", H | {"prior": "route", "m_level": 10, "m_route": "bt"}),
]
GQ = (27, 28)


def predict_all(df, cfg):
    out = {}
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        p = MODELS["B3"](hist, val, f.cutoff, H) if cfg is None else b5_route_prior(hist, val, f.cutoff, cfg)
        assert len(p) == len(val) and np.isfinite(p).all()
        out[f.name] = np.clip(p, 0, None)
    return out


def extra_scores(df, P):
    r = {}
    for f in FOLDS:
        _, val = split(df, f)
        y, n, p = val.occupancy.to_numpy(), val.n_segments.to_numpy(), P[f.name]
        core = val.train_n.isin(CORE_TRAINS).to_numpy()
        r[f"{f.name}_core"] = weighted_rmse(y[core], p[core], n[core])
        q = val.train_n.isin((709, 710)).to_numpy()
        r[f"{f.name}_709"] = weighted_rmse(y[q], p[q], n[q])
    _, val = split(df, FOLDS[3])
    g = val.train_n.isin(GQ).to_numpy()
    y, n, p = val.occupancy.to_numpy(), val.n_segments.to_numpy(), P["F4"]
    r["F4_GQ"] = weighted_rmse(y[g], p[g], n[g])
    r["F4_GQ_bias"] = float(np.average(p[g] - y[g], weights=1 / n[g]))
    return r


def sensitivity(df, cfgs):
    """Diagnostic only (not used for selection): CS scenarios with 21/35/49/91 days of route history."""
    rows = []
    for route, trains, tag in [(QZ, CORE_TRAINS, "QZ"), (QB, (709, 710), "QB")]:
        for keep in (21, 35, 49, 91):
            fs = [Fold(f"S-{tag}-{c[2:7]}-{keep}", c, e, trains, route, keep) for c, e in
                  [("2025-03-01", "2025-06-30"), ("2025-07-01", "2025-10-31"), ("2025-11-01", "2026-02-28")]]
            ys, ns, ps = [], [], {k: [] for k in cfgs}
            for f in fs:
                hist, val = split(df, f)
                ys.append(val.occupancy.to_numpy()); ns.append(val.n_segments.to_numpy())
                for k, cfg in cfgs.items():
                    ps[k].append(np.clip(MODELS["B3"](hist, val, f.cutoff, H) if cfg is None
                                         else b5_route_prior(hist, val, f.cutoff, cfg), 0, None))
            y, n = np.concatenate(ys), np.concatenate(ns)
            rows.append({"route": tag, "keep_days": keep} | {k: weighted_rmse(y, np.concatenate(v), n) for k, v in ps.items()})
    return pd.DataFrame(rows)


def shrink_diag(df, cfgs):
    """What each estimator does to the scored young trains: prior, weight on the prior (B), level."""
    rows = []
    for f in [FOLDS[3], CS_FOLDS[0], *CS_FOLDS[1:]]:
        hist, val = split(df, f)
        for k, cfg in cfgs.items():
            tr, ro, glob = level_table(hist, f.cutoff, cfg | {} if cfg else H | {"prior": "global", "m_level": 10})
            for tn in sorted(set(val.train_n) & set(tr.index)):
                x = tr.loc[tn]
                rows.append({"fold": f.name, "model": k, "train": tn, "trips_w": round(x._w, 1),
                             "n_eff": round(x.n_eff, 1), "own_mean": round(x["mean"], 3),
                             "prior": round(x.prior, 3), "B": round(x.B, 3), "L": round(x.L, 3), "glob": round(glob, 3)})
    return pd.DataFrame(rows)


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    P, R = {}, {}
    for name, cfg in CONFIGS:
        t0 = time.perf_counter()
        P[name] = predict_all(df, cfg)
        R[name] = p2.summarize(df, P[name]) | extra_scores(df, P[name]) | {"runtime_s": time.perf_counter() - t0}
        r = R[name]
        print(f"{name:18s} F1={r['F1_all']:.4f} F3={r['F3_all']:.4f} F2w={r['F2_warm']:.4f} F4={r['F4_all']:.4f} "
              f"F4GQ={r['F4_GQ']:.4f} QZ={r['CSQZ_pool']:.4f} QB={r['CSQB_pool']:.4f} m3w={r['mean3_warm']:.4f}", flush=True)
    # determinism: rerun the primary and compare bit for bit
    rerun = predict_all(df, dict(CONFIGS)[PRIMARY])
    deterministic = all(np.array_equal(rerun[k], P[PRIMARY][k]) for k in rerun)
    tab = pd.DataFrame(R).T

    boot = {}
    for name in P:
        if name == REF:
            continue
        row = {}
        for f in p2.ALL_FOLDS:
            _, val = split(df, f)
            lo, hi = trip_bootstrap_diff(val, P[name][f.name], P[REF][f.name])
            row[f.name] = f"{lo:+.4f}..{hi:+.4f}" + (" ✓" if hi < 0 else (" ✗" if lo > 0 else ""))
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        boot[name] = row
    # F4 restricted to 27/28 (the route this experiment targets)
    _, v4 = split(df, FOLDS[3])
    g = v4.train_n.isin(GQ).to_numpy()
    for name in boot:
        lo, hi = trip_bootstrap_diff(v4[g], P[name]["F4"][g], P[REF]["F4"][g])
        boot[name]["F4_GQ"] = f"{lo:+.4f}..{hi:+.4f}" + (" ✓" if hi < 0 else (" ✗" if lo > 0 else ""))

    sens_cfgs = {REF: None, PRIMARY: dict(CONFIGS)[PRIMARY], "B5_route_m10": dict(CONFIGS)["B5_route_m10"],
                 "B5_glob_eb": dict(CONFIGS)["B5_glob_eb"]}
    sens = sensitivity(df, sens_cfgs)
    diag = shrink_diag(df, {REF: None, PRIMARY: dict(CONFIGS)[PRIMARY], "B5_route_m10": dict(CONFIGS)["B5_route_m10"]})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    main_cols = ["F1_all", "F3_all", "F2_warm", "mean3_warm", "F4_all", "F4_GQ", "F4_GQ_bias", "CSR_all",
                 "CSQZ_pool", "CSQB_pool", "CS_pool"]
    guard_cols = ["F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709",
                  "F1_early", "F1_late", "F2_early", "F2_late"]
    cs_cols = [c for c in tab.columns if c.startswith("CS-") and c.endswith("_all")]
    L = ["# Phase 3, experiment 1: route-aware level prior (B5 / H9)", "",
         f"`scripts/run_phase3_exp1.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Peak RSS {peak:.0f} MB. Deterministic rerun of the primary identical: **{deterministic}**.",
         f"Primary candidate declared before the run: **{PRIMARY}**. Reference: **{REF}** (champion). "
         "✓ = 95% trip-bootstrap CI of the WRMSE difference entirely below 0 (better), ✗ entirely above 0 (worse).", "",
         "## Primary and guardrail scores (official WRMSE)", "", tab[main_cols].round(4).to_markdown(), "",
         "## Guardrails: core 731–734, 709/710, horizon", "", tab[guard_cols].round(4).to_markdown(), "",
         "## Cold-start scenarios (individual)", "", tab[cs_cols].round(4).to_markdown(), "",
         "## Paired trip-level bootstrap vs B3_h56", "", pd.DataFrame(boot).T.to_markdown(), "",
         "## Sensitivity to available route history (diagnostic, not used for selection)", "",
         "Same three cutoffs as CS-QZ / CS-QB, with the route keeping 21/35/49/91 days of history. Pooled WRMSE.", "",
         sens.round(4).to_markdown(index=False), "",
         "## What the estimators do to the young trains (level, prior, weight on prior B)", "",
         diag.to_markdown(index=False), ""]
    for name in [REF, PRIMARY]:
        L += [f"### {name} on F4, by train", "", breakdown(v4, P[name]["F4"], "train_n").round(4).to_markdown(), ""]
    (ROOT / "reports" / "phase3_exp1.md").write_text("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    rows = []
    for i, (name, cfg) in enumerate([c for c in CONFIGS if c[0] != REF], start=len(old) + 1):
        r = R[name]
        rows.append({"exp_id": f"E{i:03d}_{name}", "date": dt.date.today().isoformat(), "agent": "claude-code",
                     "hypothesis_id": "H9" + ("-primary" if name == PRIMARY else "-posthoc" if name.endswith("_bt") else ""), "git_sha": sha + ("+dirty" if dirty else ""),
                     "model": "B5", "config": json.dumps(cfg), "protocol_version": "v3", "seed": 0,
                     "peak_rss_mb": round(peak), "decision": "", "notes": ""}
                    | {k: round(v, 5) for k, v in r.items()})
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(f"wrote phase3_exp1.md and {len(rows)} ledger rows; peak {peak:.0f} MB; deterministic={deterministic}")


if __name__ == "__main__":
    main()
