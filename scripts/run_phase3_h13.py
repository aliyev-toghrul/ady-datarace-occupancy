"""Phase 3, H13: direction-preserving weekday/weekend pooling (pre-registered in reports/phase3_h13.md).

Usage: uv run python scripts/run_phase3_h13.py
Appends the results to reports/phase3_h13.md (below the pre-registration) and 2 ledger rows. Deterministic.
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

from ady.baselines import _trip_table  # noqa: E402
from ady.data import load  # noqa: E402
from ady.dow_pool import pooled_dow_factor  # noqa: E402
from ady.dow_split import split_dow_table  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, FOLDS, split  # noqa: E402

H = {"half_life": 56}
G10 = {"prior": "global", "m_level": 10}
R50 = {"prior": "route", "m_level": 10, "m_route": 50}
CONFIGS = [
    ("B3_h56", None),
    ("B3_h56+H13", H | G10 | {"dow_split": True}),
    ("B5_route_m10_r50", H | R50),
    ("B5_route_m10_r50+H13", H | R50 | {"dow_split": True}),
    ("B3_h56+H12", H | G10 | {"dow_pool": True}),  # context only (E041), not a candidate
]
BASE = {"B3_h56+H13": "B3_h56", "B5_route_m10_r50+H13": "B5_route_m10_r50", "B3_h56+H12": "B3_h56"}
CANDIDATES = ["B3_h56+H13", "B5_route_m10_r50+H13"]
ALPHA_ADJ = 0.05 / len(CANDIDATES)  # Bonferroni over the 2 H13 candidates
DAYS = {"weekday": [0, 1, 2, 3, 4], "Sat": [5], "Sun": [6]}
GROUPS = {"27": [27], "28": [28], "27+28": [27, 28]}


def day_stats(val, p, trains):
    v = val[val.train_n.isin(trains)].assign(p=p[val.train_n.isin(trains).to_numpy()])
    v = v.assign(dow=v.trip_date.dt.day_of_week, e=v.p - v.occupancy, w=1 / v.n_segments)
    out = {}
    for k, ds in {"all": list(range(7)), **DAYS}.items():
        g = v[v.dow.isin(ds)]
        mse = float(np.average(g.e ** 2, weights=g.w))
        bias = float(np.average(g.e, weights=g.w))
        tm = g.groupby("trip_id").e.transform("mean")
        out[k] = {"trips": g.trip_id.nunique(), "wrmse": mse ** 0.5, "actual": float(np.average(g.occupancy, weights=g.w)),
                  "pred": float(np.average(g.p, weights=g.w)), "bias": bias, "mse": mse, "bias2": bias ** 2,
                  "var_resid": mse - bias ** 2, "trip_level_mse": float(np.average(tm ** 2, weights=g.w)),
                  "within_trip_mse": float(np.average((g.e - tm) ** 2, weights=g.w))}
    return out


def factor_table(df):
    """27/28 day-of-week factors at the F4 cutoff under B3, H12 and H13, with counts and shrink weights."""
    hist, _ = split(df, FOLDS[3])
    t = _trip_table(hist)
    route_of = hist.groupby("train_n").route.first()
    g13 = split_dow_table(t, route_of, 5)
    g12 = pooled_dow_factor(t, route_of, 5).set_index(["train_n", "dow"]).f
    raw = t.groupby(["train_n", "dow"]).r.mean()
    rows = []
    for tn in (27, 28):
        x = g13[g13.train_n == tn].set_index("dow")
        for d in range(7):
            rows.append({"train": tn, "dow": d, "n_id": int(x.n_id[d]), "n_ik": int(x.n_ik[d]),
                         "raw r": raw.get((tn, d), np.nan), "B3 f": x.f_b3[d], "H12 f": g12[(tn, d)],
                         "C_route": x.C_route[d], "C": x.C[d], "w_C_prior": x.w_C_prior[d],
                         "S": x.S[d], "w_S_prior": x.w_S_prior[d], "H13 f": x.f[d]})
    tab = pd.DataFrame(rows)
    summ = []
    for tn in (27, 28):
        s = tab[tab.train == tn].set_index("dow")
        r = {"train": tn}
        for col in ("raw r", "B3 f", "H12 f", "H13 f"):
            wd = s.loc[0:4, col].mean()
            r[f"{col}: Sat/weekday"] = s.loc[5, col] / wd
            r[f"{col}: Sun/weekday"] = s.loc[6, col] / wd
            r[f"{col}: Sat/Sun"] = s.loc[5, col] / s.loc[6, col]
        summ.append(r)
    return tab, pd.DataFrame(summ).set_index("train").T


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
              f"F4GQ={r['F4_GQ']:.4f} QZ={r['CSQZ_pool']:.4f} QB={r['CSQB_pool']:.4f} m3w={r['mean3_warm']:.4f}", flush=True)
    det = {n: all(np.array_equal(e1.predict_all(df, dict(CONFIGS)[n])[k], P[n][k]) for k in P[n]) for n in CANDIDATES}

    _, v4 = split(df, FOLDS[3])
    qz = [f for f in CS_FOLDS if "QZ" in f.name]
    vqz = pd.concat([split(df, f)[1] for f in qz])
    for name in P:
        for gname, trs in GROUPS.items():
            m = v4.train_n.isin(trs).to_numpy()
            R[name][f"F4_{gname}"] = weighted_rmse(v4.occupancy[m], P[name]["F4"][m], v4.n_segments[m])
    tab = pd.DataFrame(R).T

    def boots(cand, base):
        row = {f.name: boot(split(df, f)[1], P[cand][f.name], P[base][f.name]) for f in p2.ALL_FOLDS}
        for gname, trs in GROUPS.items():
            m = v4.train_n.isin(trs).to_numpy()
            row[f"F4_{gname}"] = boot(v4[m], P[cand]["F4"][m], P[base]["F4"][m])
        for f in FOLDS:
            _, v = split(df, f)
            m = v.train_n.isin(CORE_TRAINS).to_numpy()
            row[f"{f.name}_core"] = boot(v[m], P[cand][f.name][m], P[base][f.name][m])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        return row

    BM = {f"{c} − {BASE[c]}": boots(c, BASE[c]) for c in BASE}
    BC = {f"{c} − B3_h56": boots(c, "B3_h56") for c in CANDIDATES if BASE[c] != "B3_h56"}
    ADJ = {}
    for c in CANDIDATES:
        for base in sorted({BASE[c], "B3_h56"}):
            pq = np.concatenate([P[c][f.name] for f in qz]); bq = np.concatenate([P[base][f.name] for f in qz])
            row = {"F4": boot(v4, P[c]["F4"], P[base]["F4"], ALPHA_ADJ), "CSQZ_pool": boot(vqz, pq, bq, ALPHA_ADJ)}
            for gname, trs in GROUPS.items():
                m = v4.train_n.isin(trs).to_numpy()
                row[f"F4_{gname}"] = boot(v4[m], P[c]["F4"][m], P[base]["F4"][m], ALPHA_ADJ)
            ADJ[f"{c} − {base}"] = row

    D = []
    for name in P:
        for gname, trs in GROUPS.items():
            for k, s in day_stats(v4, P[name]["F4"], trs).items():
                D.append({"model": name, "trains": gname, "days": k} | s)
    D = pd.DataFrame(D)
    ftab, fsum = factor_table(df)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t_all

    main_cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_27", "F4_28", "F4_27+28",
                 "F4_GQ_bias", "CSR_all", "CSQZ_pool", "CSQB_pool", "CS_pool"]
    guard = ["F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709",
             "F1_early", "F1_late", "F3_early", "F3_late", "F2_early", "F2_late"]
    cs_cols = [c for c in tab.columns if c.startswith("CS-") and c.endswith("_all")]
    L = ["", "## 2. Results", "",
         f"`scripts/run_phase3_h13.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s, peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs (single-threaded numpy/pandas). "
         f"Deterministic rerun identical: {det}.",
         "F4 forecast horizon: 0–27 days after the 2026-02-01 cutoff (27/28 have 3 weeks of history). CS-QZ and CS-QB horizons: 0–121 days.",
         "Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI entirely < 0, ✗ = entirely > 0.", "",
         "### Scores (official WRMSE)", "", tab[main_cols].round(4).to_markdown(), "",
         "### Guardrails: core 731–734, 709/710, horizon", "", tab[guard].round(4).to_markdown(), "",
         "### Cold-start scenarios", "", tab[cs_cols].round(4).to_markdown(), "",
         "### Paired trip bootstrap vs the matching base (95%, 2000 resamples)", "", pd.DataFrame(BM).T.to_markdown(), "",
         "### Paired trip bootstrap of the interaction candidate vs the champion B3_h56 (95%)", "", pd.DataFrame(BC).T.to_markdown(), "",
         f"### Primary targets, Bonferroni-adjusted over {len(CANDIDATES)} H13 candidates ({100 * (1 - ALPHA_ADJ):.1f}% CI)", "",
         pd.DataFrame(ADJ).T.to_markdown(), "",
         "### F4, trains 27 / 28 / pooled, by day type", "",
         "mse = bias² + var_resid, and mse = trip_level_mse + within_trip_mse. All weighted by 1/n_segments.", "",
         D.round(4).to_markdown(index=False), "",
         "### Day-of-week factors at the F4 cutoff: counts, shrink weights, B3 vs H12 vs H13", "",
         "n_id = trips on that weekday, n_ik = trips in that class. w_C_prior = weight on the route contrast. w_S_prior = weight on an even split.", "",
         ftab.round(3).to_markdown(index=False), "",
         "### Weekend split before and after (ratios of factors; raw r = unshrunk history mean)", "",
         fsum.round(3).to_markdown(), ""]
    with open(ROOT / "reports" / "phase3_h13.md", "a") as fh:
        fh.write("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    rows = []
    for i, name in enumerate(CANDIDATES, start=len(old) + 1):
        rows.append({"exp_id": f"E{i:03d}_{name}", "date": dt.date.today().isoformat(), "agent": "claude-code",
                     "hypothesis_id": "H13", "git_sha": sha + ("+dirty" if dirty else ""), "model": "B5",
                     "config": json.dumps(dict(CONFIGS)[name]), "protocol_version": "v3", "seed": 0,
                     "peak_rss_mb": round(peak), "decision": "", "notes": ""}
                    | {k: round(v, 5) for k, v in R[name].items() if k in old.columns})
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(f"appended results to phase3_h13.md and {len(rows)} ledger rows; wall {wall:.0f}s; peak {peak:.0f} MB; det={det}")


if __name__ == "__main__":
    main()
