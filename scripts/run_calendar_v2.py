"""Calendar v2 (final audit A-1): same-calendar re-evaluation, pre-registered in reports/calendar_v2.md.

Usage: uv run python scripts/run_calendar_v2.py
Appends results to reports/calendar_v2.md and 5 ledger rows (calendar v2). Deterministic.
Each model is also run on calendar v1 in the same process (baselines._CAL swapped) to measure
the calendar effect. Scoring subsets (e.g. holiday-day masks in run_phase2.summarize) always use
the v2 calendar, so v1 and v2 runs are scored on identical row sets.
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

import ady.baselines as bl  # noqa: E402
from ady.calendar import CALENDAR_VERSION, calendar_table  # noqa: E402
from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.route_prior import b5_route_prior  # noqa: E402
from ady.validation import CS_FOLDS, FOLDS, split  # noqa: E402

H = {"half_life": 56}
R50 = {"prior": "route", "m_level": 10, "m_route": 50}
CONFIGS = [  # (name, kind, cfg)
    ("B3_h56", "B3", H),
    ("B3_h56_nohol", "B3", H | {"holiday": False}),
    ("B3_h56+H11", "B5", H | {"prior": "global", "m_level": 10, "regime": True}),
    ("B5_route_m10_r50", "B5", H | R50),
    ("B5_route_m10_r50+H12", "B5", H | R50 | {"dow_pool": True}),
]
COMPARE = [("B3_h56+H11", "B3_h56"), ("B5_route_m10_r50", "B3_h56"),
           ("B5_route_m10_r50+H12", "B5_route_m10_r50"), ("B5_route_m10_r50+H12", "B3_h56")]
CANDIDATES = ["B3_h56+H11", "B5_route_m10_r50+H12"]
ALPHA_ADJ = 0.05 / len(CANDIDATES)
CAL = {"v2": calendar_table(version="v2"), "v1": calendar_table(version="v1")}
assert CALENDAR_VERSION == "v2"


def predict_all(df, kind, cfg):
    out = {}
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        p = bl.b3_level_profile(hist, val, f.cutoff, cfg) if kind == "B3" else b5_route_prior(hist, val, f.cutoff, cfg)
        assert len(p) == len(val) and np.isfinite(p).all()
        out[f.name] = np.clip(p, 0, None)
    return out


def run(df, version):
    bl._CAL = CAL[version]
    P, R = {}, {}
    for name, kind, cfg in CONFIGS:
        t0 = time.perf_counter()
        P[name] = predict_all(df, kind, cfg)
        R[name] = p2.summarize(df, P[name]) | e1.extra_scores(df, P[name]) | {"runtime_s": time.perf_counter() - t0}
    bl._CAL = CAL["v2"]
    return P, R


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    t_all = time.perf_counter()
    P2, R2 = run(df, "v2")
    P1, R1 = run(df, "v1")
    P2b, _ = run(df, "v2")
    det = all(np.array_equal(P2[n][k], P2b[n][k]) for n in P2 for k in P2[n])
    V = {f.name: split(df, f)[1] for f in p2.ALL_FOLDS}
    v4 = V["F4"]
    for R, P in ((R2, P2), (R1, P1)):
        for name in P:
            for g, trs in {"27": [27], "28": [28], "27+28": [27, 28]}.items():
                m = v4.train_n.isin(trs).to_numpy()
                R[name][f"F4_{g}"] = weighted_rmse(v4.occupancy[m], P[name]["F4"][m], v4.n_segments[m])

    # 1. calendar effect per model: v2 - v1 (identical scoring subsets)
    eff, effB = {}, {}
    for name in P2:
        ch = np.concatenate([np.abs(P2[name][k] - P1[name][k]) > 1e-12 for k in P2[name]])
        eff[name] = {"share_pred_changed": ch.mean(), "max_abs_change": max(np.abs(P2[name][k] - P1[name][k]).max() for k in P2[name]),
                     "mean3_warm v1": R1[name]["mean3_warm"], "mean3_warm v2": R2[name]["mean3_warm"],
                     "F1 hol v1": R1[name]["F1_hol"], "F1 hol v2": R2[name]["F1_hol"],
                     "F2 hol v1": R1[name]["F2_hol"], "F2 hol v2": R2[name]["F2_hol"]}
        effB[name] = {f.name: boot(V[f.name], P2[name][f.name], P1[name][f.name]) for f in FOLDS + CS_FOLDS[:1]}
    # 2. same-calendar (v2) comparisons
    S = subsets(df)
    BM = {}
    for c, b in COMPARE:
        row = {}
        for f in FOLDS[:3]:
            h, v = split(df, f)
            m = v.train_n.isin(set(h.train_n)).to_numpy()
            row[f"{f.name} warm"] = boot(v[m], P2[c][f.name][m], P2[b][f.name][m])
        for f in [FOLDS[3], *CS_FOLDS]:
            row[f.name] = boot(V[f.name], P2[c][f.name], P2[b][f.name])
        for sname, (f, m) in S.items():
            if m.any():
                row[sname] = boot(V[f.name][m], P2[c][f.name][m], P2[b][f.name][m])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        BM[f"{c} − {b}"] = row
    # 3. multiplicity-adjusted primary targets
    def pooled(P, name, keys):
        return np.concatenate([P[name][S[k][0].name][S[k][1]] for k in keys])
    def pooled_val(keys):
        return pd.concat([V[S[k][0].name][S[k][1]] for k in keys])
    ADJ = {}
    k709, ktl = ["F3_709", "F2_709", "F4_709"], ["F2_709_after_window", "F4_709_after_window"]
    ADJ["B3_h56+H11 − B3_h56"] = {
        "709 F3+F2+F4": boot(pooled_val(k709), pooled(P2, "B3_h56+H11", k709), pooled(P2, "B3_h56", k709), ALPHA_ADJ),
        "709 test-like": boot(pooled_val(ktl), pooled(P2, "B3_h56+H11", ktl), pooled(P2, "B3_h56", ktl), ALPHA_ADJ)}
    gq = v4.train_n.isin((27, 28)).to_numpy()
    qz = [f for f in CS_FOLDS if "QZ" in f.name]
    vqz = pd.concat([V[f.name] for f in qz])
    for b in ("B5_route_m10_r50", "B3_h56"):
        ADJ[f"B5_route_m10_r50+H12 − {b}"] = {
            "F4 27+28": boot(v4[gq], P2["B5_route_m10_r50+H12"]["F4"][gq], P2[b]["F4"][gq], ALPHA_ADJ),
            "CS-QZ pooled": boot(vqz, np.concatenate([P2["B5_route_m10_r50+H12"][f.name] for f in qz]),
                                 np.concatenate([P2[b][f.name] for f in qz]), ALPHA_ADJ)}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t_all

    tab2, tab1 = pd.DataFrame(R2).T, pd.DataFrame(R1).T
    main_cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_27", "F4_28", "F4_27+28",
                 "CSR_all", "CSQZ_pool", "CSQB_pool", "CS_pool", "F1_hol", "F1_norm", "F2_hol", "F2_norm"]
    guard = ["F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709",
             "F1_early", "F1_late", "F2_early", "F2_late"]
    cs_cols = [c for c in tab2.columns if c.startswith("CS-") and c.endswith("_all")]
    L = ["", "## 2. Results", "",
         f"`scripts/run_calendar_v2.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s (v2, v1 and a v2 rerun), peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs. v2 rerun identical: **{det}**.",
         "Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI < 0, ✗ = CI > 0.", "",
         "### Calendar v2 scores (official WRMSE)", "", tab2[main_cols].round(4).to_markdown(), "",
         "### Calendar v2 guardrails", "", tab2[guard].round(4).to_markdown(), "",
         "### Calendar v2 cold-start scenarios", "", tab2[cs_cols].round(4).to_markdown(), "",
         "### Calendar effect per model (v2 − v1, same model, same scoring rows)", "", pd.DataFrame(eff).T.round(4).to_markdown(), "",
         "Trip bootstrap of v2 − v1 per fold:", "", pd.DataFrame(effB).T.to_markdown(), "",
         "### Same-calendar (v2) comparisons, 95%: main folds on warm rows", "", pd.DataFrame(BM).T.to_markdown(), "",
         f"### Primary targets, Bonferroni over {len(CANDIDATES)} candidates ({100 * (1 - ALPHA_ADJ):.1f}% CI)", "",
         pd.DataFrame(ADJ).T.to_markdown(), "",
         "### For reference: the same models on calendar v1 (reproduces E-rows up to rounding)", "", tab1[main_cols].round(4).to_markdown(), ""]
    with open(ROOT / "reports" / "calendar_v2.md", "a") as fh:
        fh.write("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    new = []
    for i, (name, kind, cfg) in enumerate(CONFIGS, start=len(old) + 1):
        new.append({"exp_id": f"E{i:03d}_{name}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
                    "hypothesis_id": "A-1 calendar v2", "git_sha": sha + ("+dirty" if dirty else ""), "model": kind,
                    "config": json.dumps(cfg | {"calendar": "v2"}), "protocol_version": "v3", "seed": 0,
                    "peak_rss_mb": round(peak), "decision": "", "notes": ""}
                   | {k: round(v, 5) for k, v in R2[name].items() if k in old.columns})
    pd.concat([old, pd.DataFrame(new)], ignore_index=True).to_csv(ledger, index=False)
    for name in R2:
        print(f"{name:22s} v1 m3w={R1[name]['mean3_warm']:.4f}  v2 m3w={R2[name]['mean3_warm']:.4f} F1={R2[name]['F1_all']:.4f} "
              f"F3={R2[name]['F3_all']:.4f} F2w={R2[name]['F2_warm']:.4f} F4={R2[name]['F4_all']:.4f} F4GQ={R2[name]['F4_27+28']:.4f} "
              f"QZ={R2[name]['CSQZ_pool']:.4f} QB={R2[name]['CSQB_pool']:.4f}")
    print(f"appended to calendar_v2.md and {len(new)} ledger rows; wall {wall:.0f}s; peak {peak:.0f} MB; det={det}")


if __name__ == "__main__":
    main()
