"""Phase 2 experiments (cold start, stacked LightGBM, holiday features) on all folds.

Usage: uv run python scripts/run_phase2.py
Writes reports/phase2.md and appends one ledger row per config. Deterministic.
"""

from __future__ import annotations

import datetime as dt
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ady.baselines import _CAL, MODELS
from ady.data import load
from ady.gbm import CAL_FEATURES, StackedGBM
from ady.metric import weighted_rmse
from ady.validation import CS_FOLDS, FOLDS, breakdown, score, split, trip_bootstrap_diff

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "v3"
REF = "B3_h56"
CONFIGS = [  # (name, kind, model/params, cfg, hypothesis)
    ("B2_h56", "base", "B2", {"half_life": 56}, "ref"),
    ("B3_h56", "base", "B3", {"half_life": 56}, "ref"),
    ("B3_h56_ml2", "base", "B3", {"half_life": 56, "m_level": 2}, "H6"),
    ("B4_t0", "base", "B4", {"tau": 0}, "H6-coldstart"),
    ("B4_t14", "base", "B4", {"tau": 14}, "H6-coldstart"),
    ("B4_t45", "base", "B4", {"tau": 45}, "H6-coldstart"),
    ("B4_t120", "base", "B4", {"tau": 120}, "H6-coldstart"),
    ("B4_t45_hl56", "base", "B4", {"tau": 45, "hl_long": 56}, "H6-coldstart"),
    ("B4_t45_season", "base", "B4", {"tau": 45, "season": True}, "H2-season"),
    ("B4_t45_nohol", "base", "B4", {"tau": 45, "holiday": False}, "H3-holiday"),
    ("G_resid", "gbm", {}, {"target": "resid_b3"}, "H4"),
    ("G_y", "gbm", {}, {"target": "y"}, "H4"),
    ("G_resid_l31", "gbm", {"num_leaves": 31, "min_data_in_leaf": 50}, {"target": "resid_b3"}, "H4"),
    ("G_y_l31", "gbm", {"num_leaves": 31, "min_data_in_leaf": 50}, {"target": "y"}, "H4"),
    ("G_y_nocal", "gbm", {}, {"target": "y", "drop": tuple(CAL_FEATURES)}, "H3-holiday"),
    ("G_resid_l31_nomonth", "gbm", {"num_leaves": 31, "min_data_in_leaf": 50}, {"target": "resid_b3", "drop": ("month", "ly_month")}, "H4-season-confound"),
    ("G_resid_nocal", "gbm", {}, {"target": "resid_b3", "drop": tuple(CAL_FEATURES)}, "H3-holiday"),
    ("G_resid_l31_nocal", "gbm", {"num_leaves": 31, "min_data_in_leaf": 50}, {"target": "resid_b3", "drop": tuple(CAL_FEATURES)}, "H3-holiday"),
]
ALL_FOLDS = FOLDS + CS_FOLDS
SHARED_CACHE: dict = {}


def run_config(df, name, kind, model, cfg):
    preds, info = {}, {}
    for f in ALL_FOLDS:
        hist, val = split(df, f)
        if kind == "base":
            p = MODELS[model](hist, val, f.cutoff, cfg)
        else:
            g = StackedGBM(model, target=cfg["target"], drop=cfg.get("drop", ()))
            g._cache = SHARED_CACHE
            key = f.name if f.truncate_route else "full"
            g.fit(f.data(df)[lambda d: d.trip_date < f.cutoff], f.cutoff, key=key)
            p = g.predict(hist, val, f.cutoff)
            info[f.name] = g.best_iter
        assert len(p) == len(val) and np.isfinite(p).all(), (name, f.name)
        preds[f.name] = np.clip(p, 0, None)  # general nonnegativity rule; no upper cap
    return preds, info


def summarize(df, preds):
    r = {}
    for f in ALL_FOLDS:
        hist, val = split(df, f)
        s = score(val, preds[f.name], f.cutoff, set(hist.train_n))
        r |= {f"{f.name}_{k}": v for k, v in s.items() if k in ("all", "early", "late", "warm")}
    vals = {f.name: split(df, f)[1] for f in CS_FOLDS}
    for grp, names in [("CS_pool", [f.name for f in CS_FOLDS]), ("CSQZ_pool", [n for n in vals if "QZ" in n]),
                       ("CSQB_pool", [n for n in vals if "QB" in n])]:
        y = np.concatenate([vals[n].occupancy for n in names])
        n = np.concatenate([vals[n].n_segments for n in names])
        r[grp] = weighted_rmse(y, np.concatenate([preds[k] for k in names]), n)
    r["mean3_warm"] = float(np.mean([r[f"{n}_warm"] for n in ("F1", "F3", "F2")]))
    for fn in ("F1", "F2"):
        _, val = split(df, next(f for f in FOLDS if f.name == fn))
        hol = (_CAL.daytype.reindex(val.trip_date).to_numpy() != "normal")
        y, n, p = val.occupancy.to_numpy(), val.n_segments.to_numpy(), preds[fn]
        r[f"{fn}_hol"] = weighted_rmse(y[hol], p[hol], n[hol])
        r[f"{fn}_norm"] = weighted_rmse(y[~hol], p[~hol], n[~hol])
    return r


def main() -> None:
    import sys
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None  # run a subset (+ REF for the bootstrap)
    global CONFIGS
    if only:
        CONFIGS = [c for c in CONFIGS if c[0] in only or c[0] == REF]
    report = ROOT / "reports" / ("phase2.md" if not only else "phase2_extra.md")
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    res, P, INFO = {}, {}, {}
    for name, kind, model, cfg, hyp in CONFIGS:
        t0 = time.perf_counter()
        P[name], INFO[name] = run_config(df, name, kind, model, cfg)
        r = summarize(df, P[name]) | {"runtime_s": time.perf_counter() - t0}
        res[name] = (kind, model, cfg, hyp, r)
        print(f"{name:16s} F1={r['F1_all']:.4f} F3={r['F3_all']:.4f} F2w={r['F2_warm']:.4f} F4={r['F4_all']:.4f} "
              f"CSR={r['CSR_all']:.4f} CS={r['CS_pool']:.4f} m3w={r['mean3_warm']:.4f} ({r['runtime_s']:.0f}s)", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    tab = pd.DataFrame({n: v[4] for n, v in res.items()}).T

    # paired trip bootstrap vs REF on every fold
    boot = {}
    for name in res:
        if name == REF:
            continue
        row = {}
        for f in ALL_FOLDS:
            _, val = split(df, f)
            lo, hi = trip_bootstrap_diff(val, P[name][f.name], P[REF][f.name])
            row[f.name] = f"{lo:+.4f}..{hi:+.4f}" + (" ✓" if hi < 0 else (" ✗" if lo > 0 else ""))
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        boot[name] = row

    main_cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "F4_all", "CSR_all", "CS_pool", "CSQZ_pool", "CSQB_pool", "mean3_warm", "runtime_s"]
    hz_cols = [c for c in tab.columns if c.endswith(("_early", "_late")) and c[:2] in ("F1", "F3", "F2")]
    cs_cols = [c for c in tab.columns if c.startswith("CS-") and c.endswith("_all")]
    hol_cols = ["F1_hol", "F1_norm", "F2_hol", "F2_norm"]
    L = ["# Phase 2 results (protocol v3)", "",
         f"`scripts/run_phase2.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. Peak RSS {peak:.0f} MB. LightGBM num_threads=2, deterministic.",
         "Reference for the bootstrap: **B3_h56** (Phase-1 champion). ✓ means the 95% CI of the WRMSE difference is entirely below 0 (better), ✗ entirely above 0 (worse).", "",
         "## Main scores (official WRMSE)", "", tab[main_cols].round(4).to_markdown(), "",
         "## Early (public-like) vs late (private-like) horizon", "", tab[hz_cols].round(4).to_markdown(), "",
         "## Cold-start scenarios (individual)", "", tab[cs_cols].round(4).to_markdown(), "",
         "## Holiday-affected days (daytype ≠ normal) vs ordinary days", "", tab[hol_cols].round(4).to_markdown(), "",
         "## Paired trip-level bootstrap vs B3_h56 (95% CI of WRMSE difference)", "", pd.DataFrame(boot).T.to_markdown(), "",
         "## GBM early-stopping iterations per fold", "", pd.DataFrame({k: v for k, v in INFO.items() if v}).T.to_markdown(), ""]
    for name in [n for n in [REF, "B4_t45", "G_y"] if n in P]:
        for fn in ("F1", "F2", "F4"):
            f = next(x for x in FOLDS if x.name == fn)
            _, val = split(df, f)
            L += [f"### {name} on {fn}, by train", "", breakdown(val, P[name][fn], "train_n").round(4).to_markdown(), ""]
    report.write_text("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    rows = []
    for i, (name, (kind, model, cfg, hyp, r)) in enumerate([(k, v) for k, v in res.items() if not (only and k == REF and k not in only)], start=len(old) + 1):
        rows.append({"exp_id": f"E{i:03d}_{name}", "date": dt.date.today().isoformat(), "agent": "claude-code",
                     "hypothesis_id": hyp, "git_sha": sha + ("+dirty" if dirty else ""),
                     "model": model if kind == "base" else "LightGBM-stacked",
                     "config": json.dumps(cfg if kind == "base" else {"params": model, **{k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}}, ensure_ascii=False),
                     "protocol_version": PROTOCOL, "seed": 0, "peak_rss_mb": round(peak), "decision": "", "notes": ""}
                    | {k: round(v, 5) for k, v in r.items()})
    new = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    new.to_csv(ledger, index=False)
    print(f"wrote {report.name} and {len(rows)} ledger rows; peak {peak:.0f} MB")


if __name__ == "__main__":
    main()
