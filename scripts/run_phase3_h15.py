"""Phase 3 March-gap sprint: H15a/H15b/H15ab (holiday), H5 (extra-day level), half-life 42/70. Calendar v2.

Pre-registered in reports/phase3_h15.md §1 (commit 6915e62). Usage: uv run python scripts/run_phase3_h15.py
Appends §2 results to reports/phase3_h15.md and one ledger row per candidate. Deterministic, B3 only (~1-2 min).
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

from ady.baselines import _CAL, b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.validation import CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
H = {"half_life": 56}
CONFIGS = {
    "B3_h56": H,
    "H15a": H | {"hol_scheme": "half"},
    "H15b": H | {"hol_pool": True},
    "H15ab": H | {"hol_scheme": "half", "hol_pool": True},
    "H5": H | {"extra_level": False},
    "B3_h42": {"half_life": 42},
    "B3_h70": {"half_life": 70},
}
HYP = {"H15a": "H15a", "H15b": "H15b", "H15ab": "H15ab (diagnostic)", "H5": "H5", "B3_h42": "C (half-life)", "B3_h70": "C (half-life)"}


def predict_all(df, cfg):
    out = {}
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        p = b3_level_profile(hist, val, f.cutoff, cfg)
        assert len(p) == len(val) and np.isfinite(p).all()
        out[f.name] = np.clip(p, 0, None)
    return out


def hol(v):
    return (_CAL.daytype.reindex(v.trip_date).to_numpy() != "normal")


def main(heading: str = "## 2. Results (calendar v2)") -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    t0 = time.perf_counter()
    P = {n: predict_all(df, c) for n, c in CONFIGS.items()}
    champ = e1.predict_all(df, None)
    same_champ = all(np.array_equal(P["B3_h56"][k], champ[k]) for k in champ)
    det = all(all(np.array_equal(predict_all(df, c)[k], P[n][k]) for k in P[n]) for n, c in CONFIGS.items() if n != "B3_h56")
    V, Hh = {}, {}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)
    f3_ident = {n: bool(np.array_equal(P[n]["F3"], P["B3_h56"]["F3"])) for n in P}
    R = {n: p2.summarize(df, P[n]) | e1.extra_scores(df, P[n]) for n in P}
    S = subsets(df)

    def pooled(names, masks, c):
        v = pd.concat([V[k][m] for k, m in zip(names, masks)])
        return v, np.concatenate([P[c][k][m] for k, m in zip(names, masks)]), np.concatenate([P["B3_h56"][k][m] for k, m in zip(names, masks)])

    BM = {}
    for c in [n for n in P if n != "B3_h56"]:
        row = {}
        for f in FOLDS[:3]:
            m = V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy()
            row[f"{f.name} warm"] = boot(V[f.name][m], P[c][f.name][m], P["B3_h56"][f.name][m])
        v1 = V["F1"]
        e = ((v1.trip_date - pd.Timestamp("2025-03-01")).dt.days < EARLY_DAYS).to_numpy()
        row["F1_early"] = boot(v1[e], P[c]["F1"][e], P["B3_h56"]["F1"][e])
        for fn in ("F1", "F2"):
            m = hol(V[fn]) & V[fn].train_n.isin(set(Hh[fn].train_n)).to_numpy()
            row[f"{fn}_hol"] = boot(V[fn][m], P[c][fn][m], P["B3_h56"][fn][m])
        ms = [hol(V[k]) & V[k].train_n.isin(set(Hh[k].train_n)).to_numpy() for k in ("F1", "F2")]
        row["F12_hol"] = boot(*pooled(["F1", "F2"], ms, c))
        csn = [f.name for f in CS_FOLDS]
        row["CS_hol"] = boot(*pooled(csn, [hol(V[k]) for k in csn], c))
        for f in [FOLDS[3], *CS_FOLDS]:
            row[f.name] = boot(V[f.name], P[c][f.name], P["B3_h56"][f.name])
        for sname in ("F1_core", "F3_core", "F2_core", "F1_709", "F2_709", "F4_27+28"):
            f, m = S[sname]
            row[sname] = boot(V[f.name][m], P[c][f.name][m], P["B3_h56"][f.name][m])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        BM[f"{c} − B3_h56"] = row

    # test-period exposure (aggregates only): fit at the real cutoff, predict test.csv rows
    test = load("test").reset_index(drop=True)
    cut = "2026-03-01"
    grp = test.train_n.map(lambda t: "27/28" if t in (27, 28) else ("709/710" if t in (709, 710) else "731-734"))
    dtp = _CAL.daytype.reindex(test.trip_date).to_numpy()
    win = np.where(test.trip_date < "2026-04-16", "pub", "priv")
    T = {n: np.clip(b3_level_profile(df, test, cut, c), 0, None) for n, c in CONFIGS.items()}
    ex = pd.DataFrame({"grp": grp, "daytype": dtp, "win": win} | {n: T[n] for n in T})
    EXPO = ex.groupby(["win", "grp", "daytype"])[list(T)].mean().round(3)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t0

    tab = pd.DataFrame(R).T
    cols = ["F1_all", "F1_early", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F1_hol", "F1_norm", "F2_hol", "F2_norm",
            "F4_all", "F4_GQ", "CSR_all", "CSQZ_pool", "CSQB_pool", "F1_core", "F3_core", "F2_core", "F1_709", "F2_709"]
    L = ["", heading, "",
         f"`scripts/run_phase3_h15.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s, peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs.",
         f"B3_h56 here equals the champion's predictions: **{same_champ}**. Deterministic rerun identical: **{det}**. "
         f"F3 bit-identical to B3 (no long blocks in F3): {f3_ident}.",
         "Sign convention: CI of WRMSE(candidate) − WRMSE(B3_h56), 2000 trip resamples, seed 0. Negative = better. ✓ = CI < 0, ✗ = CI > 0. "
         "`*_hol` = warm rows with a non-normal daytype. `CS_hol` = holiday rows pooled over CSR and CS-QZ/QB.", "",
         "### Scores (official WRMSE)", "", tab[cols].round(4).to_markdown(), "",
         "### Paired trip bootstrap (95%)", "", pd.DataFrame(BM).T.to_markdown(), "",
         "### Test-period exposure: mean prediction by window × group × daytype (aggregates only; fit on all history < 2026-03-01)", "",
         EXPO.to_markdown(), ""]
    with open(ROOT / "reports" / "phase3_h15.md", "a") as fh:
        fh.write("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    rows = [{"exp_id": f"E{len(old) + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": HYP[n], "git_sha": sha + ("+dirty" if dirty else ""), "model": "B3",
             "config": json.dumps(CONFIGS[n] | {"calendar": "v2"}), "protocol_version": "v3", "seed": 0,
             "runtime_s": round(wall, 1), "peak_rss_mb": round(peak), "decision": "", "notes": "reports/phase3_h15.md"}
            | {k: round(v, 5) for k, v in R[n].items() if k in old.columns}
            for i, n in enumerate([n for n in P if n != "B3_h56"], start=1)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    for n in R:
        r = R[n]
        print(f"{n:8s} m3w={r['mean3_warm']:.4f} F1={r['F1_all']:.4f} F1e={r['F1_early']:.4f} F1hol={r['F1_hol']:.4f} F2hol={r['F2_hol']:.4f} "
              f"F3={r['F3_all']:.4f} F2w={r['F2_warm']:.4f} F4GQ={r['F4_GQ']:.4f} CSQZ={r['CSQZ_pool']:.4f} CSQB={r['CSQB_pool']:.4f}")
    print(json.dumps(BM, ensure_ascii=False, indent=0))
    print(f"same_champ={same_champ} det={det} wall={wall:.0f}s peak={peak:.0f}MB")


if __name__ == "__main__":
    main()
