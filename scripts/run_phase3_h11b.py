"""Phase 3, H11b (EXPLORATORY, post hoc): pre-registered in reports/phase3_h11b.md. Calendar v2.

Usage: uv run python scripts/run_phase3_h11b.py
Appends results to reports/phase3_h11b.md and 1 ledger row. Deterministic.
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
from run_phase3_h11 import subsets  # noqa: E402

from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CS_FOLDS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
H = {"half_life": 56}
G = H | {"prior": "global", "m_level": 10, "regime": True}
CONFIGS = [("B3_h56", None), ("B3_h56+H11", G), ("B3_h56+H11b", G | {"regime_glob": "raw"})]
COMPARE = [("B3_h56+H11b", "B3_h56"), ("B3_h56+H11b", "B3_h56+H11")]


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    t_all = time.perf_counter()
    P, R = {}, {}
    for name, cfg in CONFIGS:
        P[name] = e1.predict_all(df, cfg)
        R[name] = p2.summarize(df, P[name]) | e1.extra_scores(df, P[name])
    det = all(np.array_equal(e1.predict_all(df, dict(CONFIGS)["B3_h56+H11b"])[k], P["B3_h56+H11b"][k]) for k in P["B3_h56"])
    V = {f.name: split(df, f)[1] for f in p2.ALL_FOLDS}
    S = subsets(df)
    # bit-identity of non-709/710 rows vs B3 on every fold/scenario
    ident = all(np.array_equal(P["B3_h56+H11b"][f][~V[f].train_n.isin([709, 710]).to_numpy()],
                               P["B3_h56"][f][~V[f].train_n.isin([709, 710]).to_numpy()]) for f in V)
    rows = []
    for name in P:
        for sname, (f, m) in S.items():
            if m.any():
                y, n, p = V[f.name].occupancy.to_numpy()[m], V[f.name].n_segments.to_numpy()[m], P[name][f.name][m]
                rows.append({"model": name, "subset": sname, "wrmse": weighted_rmse(y, p, n),
                             "bias": float(np.average(p - y, weights=1 / n))})
    D = pd.DataFrame(rows).pivot(index="subset", columns="model", values=["wrmse", "bias"])
    BM = {}
    for c, b in COMPARE:
        row = {}
        for f in FOLDS[:3]:
            h, v = split(df, f)
            m = v.train_n.isin(set(h.train_n)).to_numpy()
            row[f"{f.name} warm"] = boot(v[m], P[c][f.name][m], P[b][f.name][m])
        for f in [FOLDS[3], *CS_FOLDS]:
            row[f.name] = boot(V[f.name], P[c][f.name], P[b][f.name])
        for sname, (f, m) in S.items():
            if m.any():
                row[sname] = boot(V[f.name][m], P[c][f.name][m], P[b][f.name][m])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        BM[f"{c} − {b}"] = row
    k709, ktl = ["F3_709", "F2_709", "F4_709"], ["F2_709_after_window", "F4_709_after_window"]
    def pooled(name, keys):
        return np.concatenate([P[name][S[k][0].name][S[k][1]] for k in keys])
    def pv(keys):
        return pd.concat([V[S[k][0].name][S[k][1]] for k in keys])
    ADJ = {f"{c} − {b}": {"709 F3+F2+F4": boot(pv(k709), pooled(c, k709), pooled(b, k709), 0.025),
                          "709 test-like": boot(pv(ktl), pooled(c, ktl), pooled(b, ktl), 0.025)} for c, b in COMPARE}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t_all
    tab = pd.DataFrame(R).T
    cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_GQ", "CSR_all", "CSQZ_pool", "CSQB_pool",
            "F1_core", "F3_core", "F2_core", "F4_core", "F3_709", "F2_709", "F4_709"]
    L = ["", "## 2. Results (EXPLORATORY, post hoc, calendar v2)", "",
         f"`scripts/run_phase3_h11b.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s, peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs. Deterministic rerun identical: **{det}**. "
         f"Non-709/710 rows bit-identical to B3 on all {len(V)} folds/scenarios: **{ident}**.",
         "Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI < 0, ✗ = CI > 0.", "",
         "### Scores (official WRMSE)", "", tab[cols].round(4).to_markdown(), "",
         "### 709/710 and guardrail subsets", "", D.round(4).to_markdown(), "",
         "### Paired trip bootstrap (95%; main folds on warm rows)", "", pd.DataFrame(BM).T.to_markdown(), "",
         "### 709/710 primary targets (97.5%, same convention as H11)", "", pd.DataFrame(ADJ).T.to_markdown(), ""]
    with open(ROOT / "reports" / "phase3_h11b.md", "a") as fh:
        fh.write("\n".join(L) + "\n")
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    new = {"exp_id": f"E{len(old) + 1:03d}_B3_h56+H11b_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
           "hypothesis_id": "H11b (exploratory, post hoc)", "git_sha": sha + ("+dirty" if dirty else ""), "model": "B5",
           "config": json.dumps(dict(CONFIGS)["B3_h56+H11b"] | {"calendar": "v2"}), "protocol_version": "v3", "seed": 0,
           "peak_rss_mb": round(peak), "decision": "", "notes": ""} | {k: round(v, 5) for k, v in R["B3_h56+H11b"].items() if k in old.columns}
    pd.concat([old, pd.DataFrame([new])], ignore_index=True).to_csv(ledger, index=False)
    for n in R:
        print(f"{n:14s} m3w={R[n]['mean3_warm']:.4f} F3={R[n]['F3_all']:.4f} F2w={R[n]['F2_warm']:.4f} F4={R[n]['F4_all']:.4f} "
              f"F2core={R[n]['F2_core']:.4f} F4GQ={R[n]['F4_GQ']:.4f} 709: F3={R[n]['F3_709']:.4f} F2={R[n]['F2_709']:.4f} F4={R[n]['F4_709']:.4f}")
    print(f"det={det} ident={ident} wall={wall:.0f}s peak={peak:.0f}MB")


if __name__ == "__main__":
    main()
