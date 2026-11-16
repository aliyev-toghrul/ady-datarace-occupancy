"""Phase 3, H11: 709/710 reduced-trainset regime (pre-registered in reports/phase3_h11.md).

Usage: uv run python scripts/run_phase3_h11.py
Appends results to reports/phase3_h11.md and 2 ledger rows. Deterministic.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase2 as p2  # noqa: E402
import run_phase3_exp1 as e1  # noqa: E402
from run_phase3_exp2 import boot  # noqa: E402

from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.regime import in_regime, regime_months, regime_ratio  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, FOLDS, split  # noqa: E402

H = {"half_life": 56}
G10 = {"prior": "global", "m_level": 10}
R50 = {"prior": "route", "m_level": 10, "m_route": 50}
CONFIGS = [("B3_h56", None), ("B3_h56+H11", H | G10 | {"regime": True}),
           ("B5_route_m10_r50", H | R50), ("B5_route_m10_r50+H11", H | R50 | {"regime": True})]
BASE = {"B3_h56+H11": "B3_h56", "B5_route_m10_r50+H11": "B5_route_m10_r50"}
ALPHA_ADJ = 0.05 / len(BASE)
Q = (709, 710)


def subsets(df):
    """Named (fold, mask) subsets of scored rows for the 709/710 diagnostics."""
    out = {}
    for f in FOLDS:
        _, v = split(df, f)
        q = v.train_n.isin(Q).to_numpy()
        reg = in_regime(v.train_n, v.trip_date)
        out[f"{f.name}_709"] = (f, q)
        if f.name in ("F3", "F2"):
            out[f"{f.name}_709_in_window"] = (f, q & reg)
        if f.name in ("F2", "F4"):
            out[f"{f.name}_709_after_window"] = (f, q & ~reg)
        out[f"{f.name}_core"] = (f, v.train_n.isin(CORE_TRAINS).to_numpy())
        if f.name == "F4":
            out["F4_27+28"] = (f, v.train_n.isin((27, 28)).to_numpy())
    return out


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    P, R = {}, {}
    t_all = time.perf_counter()
    for name, cfg in CONFIGS:
        t0 = time.perf_counter()
        P[name] = e1.predict_all(df, cfg)
        R[name] = p2.summarize(df, P[name]) | e1.extra_scores(df, P[name]) | {"runtime_s": time.perf_counter() - t0}
        r = R[name]
        print(f"{name:22s} F1={r['F1_all']:.4f} F3={r['F3_all']:.4f} F2w={r['F2_warm']:.4f} F4={r['F4_all']:.4f} "
              f"709: F3={r['F3_709']:.4f} F2={r['F2_709']:.4f} F4={r['F4_709']:.4f} QB={r['CSQB_pool']:.4f} m3w={r['mean3_warm']:.4f}", flush=True)
    det = {n: all(np.array_equal(e1.predict_all(df, dict(CONFIGS)[n])[k], P[n][k]) for k in P[n]) for n in BASE}

    S = subsets(df)
    V = {f.name: split(df, f)[1] for f in FOLDS}
    rows = []
    for name in P:
        for sname, (f, m) in S.items():
            v, p = V[f.name], P[name][f.name]
            if not m.any():
                continue
            w = 1 / v.n_segments.to_numpy()[m]
            rows.append({"model": name, "subset": sname, "trips": v.trip_id[m].nunique(),
                         "wrmse": weighted_rmse(v.occupancy.to_numpy()[m], p[m], v.n_segments.to_numpy()[m]),
                         "bias": float(np.average(p[m] - v.occupancy.to_numpy()[m], weights=w)),
                         "actual": float(np.average(v.occupancy.to_numpy()[m], weights=w)),
                         "pred": float(np.average(p[m], weights=w))})
    # pooled primary: 709/710 on F3+F2+F4, and the test-like subset (after window: F2 Dec-Feb + F4)
    def pooled(name, keys):
        y = np.concatenate([V[S[k][0].name].occupancy.to_numpy()[S[k][1]] for k in keys])
        n = np.concatenate([V[S[k][0].name].n_segments.to_numpy()[S[k][1]] for k in keys])
        p = np.concatenate([P[name][S[k][0].name][S[k][1]] for k in keys])
        return y, n, p
    PRIM = {"709_F3+F2+F4": ["F3_709", "F2_709", "F4_709"], "709_test_like": ["F2_709_after_window", "F4_709_after_window"]}
    for name in P:
        for pn, keys in PRIM.items():
            y, n, p = pooled(name, keys)
            rows.append({"model": name, "subset": pn, "trips": None, "wrmse": weighted_rmse(y, p, n),
                         "bias": float(np.average(p - y, weights=1 / n)), "actual": float(np.average(y, weights=1 / n)),
                         "pred": float(np.average(p, weights=1 / n))})
    D = pd.DataFrame(rows)

    def pooled_val(keys):
        return pd.concat([V[S[k][0].name][S[k][1]] for k in keys])

    BM, ADJ = {}, {}
    for c, b in BASE.items():
        row = {f.name: boot(split(df, f)[1], P[c][f.name], P[b][f.name]) for f in p2.ALL_FOLDS}
        for sname, (f, m) in S.items():
            if m.any():
                row[sname] = boot(V[f.name][m], P[c][f.name][m], P[b][f.name][m])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        BM[f"{c} − {b}"] = row
        a = {}
        for pn, keys in PRIM.items():
            vv = pooled_val(keys)
            a[pn] = boot(vv, pooled(c, keys)[2], pooled(b, keys)[2], ALPHA_ADJ)
        for k in ("F3_709", "F2_709", "F4_709"):
            f, m = S[k]
            a[k] = boot(V[f.name][m], P[c][f.name][m], P[b][f.name][m], ALPHA_ADJ)
        ADJ[f"{c} − {b}"] = a
    BC = {"B5_route_m10_r50+H11 − B3_h56": {f.name: boot(split(df, f)[1], P["B5_route_m10_r50+H11"][f.name], P["B3_h56"][f.name])
                                              for f in p2.ALL_FOLDS}}
    rho = {f.name: regime_ratio(split(df, f)[0]) for f in FOLDS + CS_FOLDS} | {"test (2026-03-01)": regime_ratio(df)}
    months = regime_months(df)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t_all
    tab = pd.DataFrame(R).T

    main_cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_GQ", "CSR_all", "CSQZ_pool", "CSQB_pool", "CS_pool"]
    guard = ["F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709",
             "F1_early", "F1_late", "F3_early", "F3_late", "F2_early", "F2_late"]
    cs_cols = [c for c in tab.columns if c.startswith("CS-") and c.endswith("_all")]
    L = ["", "## 2. Results", "",
         f"`scripts/run_phase3_h11.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s, peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs. Deterministic rerun identical: {det}.",
         "Sign convention: CI of WRMSE(candidate) − WRMSE(matching base). Negative = better. ✓ = CI < 0, ✗ = CI > 0.", "",
         "### ρ at each cutoff (history only)", "", pd.Series(rho, name="rho").round(4).to_frame().to_markdown(), "",
         "### Scores (official WRMSE)", "", tab[main_cols].round(4).to_markdown(), "",
         "### Guardrails: core, 709/710, horizon", "", tab[guard].round(4).to_markdown(), "",
         "### Cold-start scenarios (expected identical: ρ undefined)", "", tab[cs_cols].round(4).to_markdown(), "",
         "### 709/710 and guardrail subsets: WRMSE, bias, actual and predicted means", "", D.round(4).to_markdown(index=False), "",
         "### Paired trip bootstrap vs the matching base (95%)", "", pd.DataFrame(BM).T.to_markdown(), "",
         f"### Primary targets, Bonferroni over {len(BASE)} candidates ({100 * (1 - ALPHA_ADJ):.1f}% CI)", "", pd.DataFrame(ADJ).T.to_markdown(), "",
         "### Interaction candidate vs champion (95%)", "", pd.DataFrame(BC).T.to_markdown(), "",
         "### Monthly 709/710 vs control levels behind ρ (full history, aggregate)", "", months.round(3).to_markdown(), ""]
    with open(ROOT / "reports" / "phase3_h11.md", "a") as fh:
        fh.write("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    new = []
    for i, name in enumerate(BASE, start=len(old) + 1):
        new.append({"exp_id": f"E{i:03d}_{name}", "date": dt.date.today().isoformat(), "agent": "claude-code",
                    "hypothesis_id": "H11", "git_sha": sha + ("+dirty" if dirty else ""), "model": "B5",
                    "config": json.dumps(dict(CONFIGS)[name]), "protocol_version": "v3", "seed": 0,
                    "peak_rss_mb": round(peak), "decision": "", "notes": ""}
                   | {k: round(v, 5) for k, v in R[name].items() if k in old.columns})
    pd.concat([old, pd.DataFrame(new)], ignore_index=True).to_csv(ledger, index=False)
    print(f"appended to phase3_h11.md and {len(new)} ledger rows; wall {wall:.0f}s; peak {peak:.0f} MB; det={det}")


if __name__ == "__main__":
    main()
