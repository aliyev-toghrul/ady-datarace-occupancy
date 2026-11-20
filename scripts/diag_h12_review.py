"""H12 review diagnostics (Codex review C2C-001, 2026-11-20). RETROSPECTIVE, NOT VALIDATION.

Usage: uv run python scripts/diag_h12_review.py > reports/phase3_exp2_review.md

Uses only the frozen H12 configurations from scripts/run_phase3_exp2.py. Nothing is tuned and
no ledger row is written. Output is aggregates only.
  A. Component isolation (P1-01). B3 vs B3+H12 on each fold's history: the day-of-week table,
     the holiday table, the network mean, per-train levels, and which validation predictions move.
     This part uses no validation labels.
  B. Per-train 27 / 28 day-type diagnostics on F4 (P1-02), calendar v1 (as frozen) and v2.
     F4 labels were already inspected by H12/H13, so this describes them and is not evidence.
  C. B3+H12 on calendar v2 (P1-04). Exploratory only: the config is frozen, but F4 is already used.
"""

from __future__ import annotations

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
from run_phase3_exp2 import CONFIGS, boot, by_day  # noqa: E402

import ady.baselines as bl  # noqa: E402
from ady.baselines import _factor, _trip_table  # noqa: E402
from ady.calendar import calendar_table  # noqa: E402
from ady.data import load  # noqa: E402
from ady.dow_pool import daily_trains, pooled_dow_factor  # noqa: E402
from ady.route_prior import _trip_levels, level_table  # noqa: E402
from ady.validation import CS_FOLDS, FOLDS, split  # noqa: E402

CAL = {"v1": calendar_table(version="v1"), "v2": calendar_table(version="v2")}
CFG = dict(CONFIGS)
H12 = CFG["B3_h56+H12"]
NOPOOL = H12 | {"dow_pool": False}
GQ = (27, 28)


def md(df, **kw):
    return df.to_markdown(**kw)


def components(df):
    rows, pred = [], []
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        t0, fd0, fh0 = _trip_levels(hist, 5, True, False)
        t1, fd1, fh1 = _trip_levels(hist, 5, True, True)
        daily = set(daily_trains(_trip_table(hist)))
        cls = lambda tr: "27/28" if tr in GQ else ("other daily" if tr in daily else "non-daily")  # noqa: E731
        d = fd0.merge(fd1, on=["train_n", "dow"], how="outer", suffixes=("0", "1"))
        d["cls"] = d.train_n.map(cls)
        d["ad"] = (d.f0 - d.f1).abs()
        h = fh0.merge(fh1, on=["direction", "daytype"], suffixes=("0", "1"))
        tr0, _, g0 = level_table(hist, f.cutoff, NOPOOL)
        tr1, _, g1 = level_table(hist, f.cutoff, H12)
        L = pd.DataFrame({"L0": tr0.L, "L1": tr1.L})
        L["cls"] = L.index.map(cls)
        rec = {"fold": f.name, "daily trains": len(daily), "glob Δ": g1 - g0,
               "holiday factor max|Δ|": float((h.f0 - h.f1).abs().max())}
        for c in ("27/28", "other daily", "non-daily"):
            rec[f"dow max|Δ| {c}"] = float(d.ad[d.cls == c].max()) if (d.cls == c).any() else np.nan
            rec[f"level max|Δ| {c}"] = float((L.L0 - L.L1)[L.cls == c].abs().max()) if (L.cls == c).any() else np.nan
        rows.append(rec)
        # predictions: B3 (reference code path), B5-global without pooling, B3+H12
        pb3 = np.clip(bl.b3_level_profile(hist, val, f.cutoff, {"half_life": 56}), 0, None)
        from ady.route_prior import b5_route_prior
        pnp = np.clip(b5_route_prior(hist, val, f.cutoff, NOPOOL), 0, None)
        ph = np.clip(b5_route_prior(hist, val, f.cutoff, H12), 0, None)
        vc = val.train_n.map(cls).to_numpy()
        prec = {"fold": f.name, "B5-global(no pool) vs B3 max|Δ|": float(np.abs(pnp - pb3).max())}
        for c in ("27/28", "other daily", "non-daily"):
            m = vc == c
            prec[f"share changed {c}"] = float((np.abs(ph[m] - pb3[m]) > 1e-12).mean()) if m.any() else np.nan
            prec[f"max|Δ| {c}"] = float(np.abs(ph[m] - pb3[m]).max()) if m.any() else np.nan
        pred.append(prec)
    return pd.DataFrame(rows).set_index("fold"), pd.DataFrame(pred).set_index("fold")


def per_train(df, P):
    _, v4 = split(df, FOLDS[3])
    out = []
    for name in P:
        for scope, trs in (("27", [27]), ("28", [28]), ("27+28", [27, 28])):
            m = v4.train_n.isin(trs).to_numpy()
            for k, s in by_day(v4, P[name]["F4"], m).items():
                out.append({"model": name, "train": scope, "days": k} | s)
    return pd.DataFrame(out)


def factors(df):
    hist, _ = split(df, FOLDS[3])
    t = _trip_table(hist)
    fb = _factor(t, ["train_n", "dow"], "r", 5)
    fp = pooled_dow_factor(t, hist.groupby("train_n").route.first(), 5)
    route = t[t.train_n.isin(GQ)].groupby("dow").r.agg(["sum", "count"])
    out = {}
    for tr in GQ:
        g = t[t.train_n == tr].groupby("dow").r.agg(["mean", "size"])
        out[f"{tr} raw ratio"], out[f"{tr} trips"] = g["mean"], g["size"]
        out[f"{tr} B3 f"] = fb[fb.train_n == tr].set_index("dow").f
        out[f"{tr} H12 f"] = fp[fp.train_n == tr].set_index("dow").f
        # weight on the train's own mean ratio: n / (n + mf)
        out[f"{tr} own weight"] = g["size"] / (g["size"] + 5)
    out["route pooled f"] = (route["sum"] + 5) / (route["count"] + 5)
    out["route trips"] = route["count"]
    return pd.DataFrame(out).round(3)


def v2_b3h12(df, P2):
    R = {n: p2.summarize(df, P2[n]) | e1.extra_scores(df, P2[n]) for n in P2}
    _, v4 = split(df, FOLDS[3])
    for n in P2:
        for g, trs in {"27": [27], "28": [28], "27+28": [27, 28]}.items():
            m = v4.train_n.isin(trs).to_numpy()
            from ady.metric import weighted_rmse
            R[n][f"F4_{g}"] = weighted_rmse(v4.occupancy[m], P2[n]["F4"][m], v4.n_segments[m])
    cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_27", "F4_28", "F4_27+28",
            "CSR_all", "CSQZ_pool", "CSQB_pool"]
    tab = pd.DataFrame(R).T[cols].round(4)
    row = {}
    for f in FOLDS[:3]:
        h, v = split(df, f)
        m = v.train_n.isin(set(h.train_n)).to_numpy()
        row[f"{f.name} warm"] = boot(v[m], P2["B3_h56+H12"][f.name][m], P2["B3_h56"][f.name][m])
    for f in [FOLDS[3], *CS_FOLDS]:
        v = split(df, f)[1]
        row[f.name] = boot(v, P2["B3_h56+H12"][f.name], P2["B3_h56"][f.name])
    gq = v4.train_n.isin(GQ).to_numpy()
    row["F4_27+28"] = boot(v4[gq], P2["B3_h56+H12"]["F4"][gq], P2["B3_h56"]["F4"][gq])
    qz = [f for f in CS_FOLDS if "QZ" in f.name]
    vqz = pd.concat([split(df, f)[1] for f in qz])
    row["CS-QZ pooled"] = boot(vqz, np.concatenate([P2["B3_h56+H12"][f.name] for f in qz]),
                               np.concatenate([P2["B3_h56"][f.name] for f in qz]))
    return tab, pd.DataFrame({"B3_h56+H12 − B3_h56 (v2, 95%)": row}).T


def main():
    t0 = time.perf_counter()
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = [f"# H12 review diagnostics (retrospective, not validation)", "",
           f"`scripts/diag_h12_review.py` at git `{sha}`. These are frozen H12 configs from `run_phase3_exp2.py`: "
           "nothing is tuned and no ledger row is written. Aggregates only.", ""]
    P = {}
    for ver in ("v1", "v2"):
        bl._CAL = CAL[ver]
        P[ver] = {n: e1.predict_all(df, c) for n, c in CONFIGS}
        if ver == "v1":
            r = p2.summarize(df, P["v1"]["B3_h56+H12"]) | e1.extra_scores(df, P["v1"]["B3_h56+H12"])
            out += [f"**v1 reproduction check** vs ledger E041: mean3_warm {r['mean3_warm']:.5f} (E041 0.10425), "
                    f"F4_GQ {r['F4_GQ']:.5f} (E041 0.24990 in report, 0.2499).", ""]
            A, B = components(df)
            out += ["## A. Component isolation, calendar v1 (history only, no validation labels)", "",
                    "Δ = B3+H12 − B3 internals. 'non-daily' = 709/710, 71–74, 735/736 and other irregular trains.", "",
                    md(A.round(6)), "", "### Prediction changes vs the B3 reference (labels not used)", "", md(B.round(6)), ""]
            out += ["## B1. F4 per train, calendar v1 (as frozen; F4 already inspected)", "",
                    md(per_train(df, P["v1"]).round(4), index=False), "",
                    "## Day-of-week factors at the F4 cutoff (v1), trains 27 and 28", "", md(factors(df)), ""]
        else:
            out += ["## B2. F4 per train, calendar v2 (F4 already inspected)", "",
                    md(per_train(df, P["v2"]).round(4), index=False), ""]
            tab, ci = v2_b3h12(df, P["v2"])
            out += ["## C. All four configs on calendar v2. EXPLORATORY: B3+H12 v2 was not pre-registered", "",
                    md(tab), "", md(ci), ""]
    bl._CAL = CAL["v2"]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out += [f"Wall {time.perf_counter() - t0:.0f} s, peak RSS {peak:.0f} MB, bootstrap seed 0, 2000 resamples."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
