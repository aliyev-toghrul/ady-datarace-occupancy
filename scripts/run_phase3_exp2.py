"""Phase 3, experiment 2: route-pooled day-of-week factor (H12).

Usage: uv run python scripts/run_phase3_exp2.py
Writes reports/phase3_exp2.md and appends one ledger row per challenger. Deterministic, ~30 s.
Four pre-specified configurations, no parameter search (H12 adds no tuned parameter; the
daily-service rule DAILY_BALANCE = 0.5 was fixed from the schedule before any H12 score was seen).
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
import run_phase2 as p2  # noqa: E402
import run_phase3_exp1 as e1  # noqa: E402

from ady.baselines import _trip_table  # noqa: E402
from ady.data import load  # noqa: E402
from ady.dow_pool import DAILY_BALANCE, pooled_dow_factor  # noqa: E402
from ady.baselines import _factor  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, FOLDS, split  # noqa: E402

REF = "B3_h56"
H = {"half_life": 56}
R50 = {"prior": "route", "m_level": 10, "m_route": 50}
CONFIGS = [
    ("B3_h56", None),
    ("B3_h56+H12", H | {"prior": "global", "m_level": 10, "dow_pool": True}),
    ("B5_route_m10_r50", H | R50),
    ("B5_route_m10_r50+H12", H | R50 | {"dow_pool": True}),
]
N_CMP = len(CONFIGS) - 1
DAYS = {"weekday": [0, 1, 2, 3, 4], "Sat": [5], "Sun": [6]}


def boot(val, pa, pb, alpha=0.05, n_boot=2000, seed=0):
    w = 1 / val.n_segments.to_numpy()
    y = val.occupancy.to_numpy()
    t = pd.DataFrame({"t": val.trip_id.to_numpy(), "ea": w * (y - np.clip(pa, 0, None)) ** 2,
                      "eb": w * (y - np.clip(pb, 0, None)) ** 2, "w": w}).groupby("t").sum()
    idx = np.random.default_rng(seed).integers(0, len(t), size=(n_boot, len(t)))
    A, B, W = (t[c].to_numpy()[idx].sum(1) for c in ("ea", "eb", "w"))
    d = np.sqrt(A / W) - np.sqrt(B / W)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return f"{lo:+.4f}..{hi:+.4f}" + (" ✓" if hi < 0 else (" ✗" if lo > 0 else ""))


def by_day(val, p, mask):
    v = val[mask].assign(p=p[mask], dow=val[mask].trip_date.dt.day_of_week)
    out = {}
    for k, ds in DAYS.items():
        g = v[v.dow.isin(ds)]
        w = 1 / g.n_segments
        out[k] = {"trips": g.trip_id.nunique(), "wrmse": weighted_rmse(g.occupancy, g.p, g.n_segments),
                  "bias": float(np.average(g.p - g.occupancy, weights=w)),
                  "actual": float(np.average(g.occupancy, weights=w)), "pred": float(np.average(g.p, weights=w))}
    return out


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    P, R, RT = {}, {}, {}
    for name, cfg in CONFIGS:
        t0 = time.perf_counter()
        P[name] = e1.predict_all(df, cfg)
        RT[name] = time.perf_counter() - t0
        R[name] = p2.summarize(df, P[name]) | e1.extra_scores(df, P[name]) | {"runtime_s": RT[name]}
        r = R[name]
        print(f"{name:22s} F1={r['F1_all']:.4f} F3={r['F3_all']:.4f} F2w={r['F2_warm']:.4f} F4={r['F4_all']:.4f} "
              f"F4GQ={r['F4_GQ']:.4f} QZ={r['CSQZ_pool']:.4f} QB={r['CSQB_pool']:.4f} m3w={r['mean3_warm']:.4f} ({RT[name]:.1f}s)", flush=True)
    deterministic = all(np.array_equal(e1.predict_all(df, dict(CONFIGS)["B3_h56+H12"])[k], P["B3_h56+H12"][k]) for k in P[REF])
    tab = pd.DataFrame(R).T

    # bootstrap vs REF: 95% per fold, plus Bonferroni-adjusted (3 challengers) on the primary targets
    _, v4 = split(df, FOLDS[3])
    gq = v4.train_n.isin((27, 28)).to_numpy()
    qz = [f for f in CS_FOLDS if "QZ" in f.name]
    vqz = pd.concat([split(df, f)[1] for f in qz])
    BT, ADJ = {}, {}
    for name in P:
        if name == REF:
            continue
        row = {f.name: boot(split(df, f)[1], P[name][f.name], P[REF][f.name]) for f in p2.ALL_FOLDS}
        row["F4_GQ"] = boot(v4[gq], P[name]["F4"][gq], P[REF]["F4"][gq])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        BT[name] = row
        pq = np.concatenate([P[name][f.name] for f in qz]); rq = np.concatenate([P[REF][f.name] for f in qz])
        ADJ[name] = {"F4_GQ (98.3%)": boot(v4[gq], P[name]["F4"][gq], P[REF]["F4"][gq], 0.05 / N_CMP),
                     "CSQZ_pool (98.3%)": boot(vqz, pq, rq, 0.05 / N_CMP),
                     "F4 (98.3%)": boot(v4, P[name]["F4"], P[REF]["F4"], 0.05 / N_CMP)}

    # 27/28 by weekday / Sat / Sun on F4, and core trains on pooled CS-QZ
    D = []
    for name in P:
        for k, s in by_day(v4, P[name]["F4"], gq).items():
            D.append({"model": name, "scope": "F4 27/28", "days": k} | s)
        pq = np.concatenate([P[name][f.name] for f in qz])
        for k, s in by_day(vqz, pq, np.ones(len(vqz), bool)).items():
            D.append({"model": name, "scope": "CS-QZ pooled", "days": k} | s)
    D = pd.DataFrame(D)

    # the factors themselves for 27 at the F4 cutoff
    hist4, _ = split(df, FOLDS[3])
    t = _trip_table(hist4)
    fb = _factor(t, ["train_n", "dow"], "r", 5).query("train_n == 27").set_index("dow").f.rename("B3 factor")
    fh = pooled_dow_factor(t, hist4.groupby("train_n").route.first(), 5).query("train_n == 27").set_index("dow").f.rename("H12 factor")
    raw = t[t.train_n == 27].groupby("dow").r.agg(["mean", "size"]).rename(columns={"mean": "raw mean ratio", "size": "trips 27"})
    fac = pd.concat([raw, fb, fh], axis=1).round(3)
    fac.loc["Sun/weekday ratio"] = [None, None, fac["B3 factor"][[6]].mean() / fac["B3 factor"][:5].mean(),
                                    fac["H12 factor"][[6]].mean() / fac["H12 factor"][:5].mean()]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    main_cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_GQ", "F4_GQ_bias", "CSR_all",
                 "CSQZ_pool", "CSQB_pool", "CS_pool", "runtime_s"]
    guard = ["F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709",
             "F1_early", "F1_late", "F3_early", "F3_late", "F2_early", "F2_late"]
    cs_cols = [c for c in tab.columns if c.startswith("CS-") and c.endswith("_all")]
    L = ["# Phase 3, experiment 2: route-pooled day-of-week factor (H12)", "",
         f"`scripts/run_phase3_exp2.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Peak RSS {peak:.0f} MB. Deterministic rerun identical: **{deterministic}**. Daily-service rule: DAILY_BALANCE = {DAILY_BALANCE} (fixed before the run).",
         "Four pre-specified configurations, no parameter search. ✓ = CI of WRMSE(challenger) − WRMSE(B3_h56) entirely below 0, ✗ entirely above 0.", "",
         "## Scores (official WRMSE)", "", tab[main_cols].round(4).to_markdown(), "",
         "## Guardrails: core 731–734, 709/710, horizon", "", tab[guard].round(4).to_markdown(), "",
         "## Cold-start scenarios", "", tab[cs_cols].round(4).to_markdown(), "",
         "## Paired trip bootstrap vs B3_h56 (95%, 2000 resamples)", "", pd.DataFrame(BT).T.to_markdown(), "",
         f"## Multiplicity-adjusted CIs on the primary targets (Bonferroni over {N_CMP} challengers, 98.3%)", "",
         pd.DataFrame(ADJ).T.to_markdown(), "",
         "## Weekday / Saturday / Sunday: error, bias and occupancy (weighted by 1/n_segments)", "",
         D.round(4).to_markdown(index=False), "",
         "## Day-of-week factors for train 27 at the F4 cutoff", "", fac.to_markdown(), ""]
    (ROOT / "reports" / "phase3_exp2.md").write_text("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    rows = []
    for i, (name, cfg) in enumerate([c for c in CONFIGS if c[0] not in (REF, "B5_route_m10_r50")], start=len(old) + 1):
        rows.append({"exp_id": f"E{i:03d}_{name}", "date": dt.date.today().isoformat(), "agent": "claude-code",
                     "hypothesis_id": "H12", "git_sha": sha + ("+dirty" if dirty else ""), "model": "B5",
                     "config": json.dumps(cfg), "protocol_version": "v3", "seed": 0, "peak_rss_mb": round(peak),
                     "decision": "", "notes": ""} | {k: round(v, 5) for k, v in R[name].items()})
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(f"wrote phase3_exp2.md and {len(rows)} ledger rows; peak {peak:.0f} MB; deterministic={deterministic}")


if __name__ == "__main__":
    main()
