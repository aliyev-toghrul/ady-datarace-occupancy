"""Phase 3, H14: fixed-weight B3 + residual-GBM blend with a train-age gate. Pre-registered in reports/phase3_h14.md.

Usage: uv run python scripts/run_phase3_h14.py
Appends results to reports/phase3_h14.md and 3 ledger rows (G_resid_calv2, H14, H14_nogate). Deterministic.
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

from ady.blend import ALPHA, MIN_AGE, H14Blend, blend  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.validation import CS_FOLDS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
H11B = {"half_life": 56, "prior": "global", "m_level": 10, "regime": True, "regime_glob": "raw"}
COMPARE = [("H14", "B3_h56"), ("H14_nogate", "B3_h56"), ("G_resid", "B3_h56")]


def fold_components(df, cache):
    C = {}
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        m = H14Blend(cache=cache).fit(f.data(df)[lambda d: d.trip_date < f.cutoff], f.cutoff,
                                       key=f.name if f.truncate_route else "full")
        C[f.name] = m.components(hist, val, f.cutoff) + (m.gbm.best_iter,)
    return C


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    t_all = time.perf_counter()
    cache: dict = {}
    C = fold_components(df, cache)
    P = {"B3_h56": e1.predict_all(df, None), "B3_h56+H11b": e1.predict_all(df, H11B),
         "G_resid": {k: np.clip(c[1], 0, None) for k, c in C.items()},
         "H14": {k: blend(c[0], c[1], c[2]) for k, c in C.items()},
         "H14_nogate": {k: blend(c[0], c[1], c[2], min_age=-np.inf) for k, c in C.items()}}
    b3_same = all(np.array_equal(np.clip(C[k][0], 0, None), P["B3_h56"][k]) for k in C)
    C2 = fold_components(df, cache)
    det = all(np.array_equal(blend(c[0], c[1], c[2]), P["H14"][k]) for k, c in C2.items())
    V = {f.name: split(df, f)[1] for f in p2.ALL_FOLDS}
    gated_in = {k: C[k][2] >= MIN_AGE for k in C}
    ident = all(np.array_equal(P["H14"][k][~gated_in[k]], P["B3_h56"][k][~gated_in[k]]) for k in C)
    part = {}
    for k in C:
        a, v = C[k][2], V[k]
        tr = pd.DataFrame({"train": v.train_n.to_numpy(), "age": a}).groupby("train").age.first()
        part[k] = {"gated in (blend)": " ".join(f"{t}" for t in tr.index[tr >= MIN_AGE]) or "—",
                   "gated out (=B3)": " ".join(f"{t}" for t in tr.index[tr < MIN_AGE]) or "—",
                   "max age out": int(tr[tr < MIN_AGE].max()) if (tr < MIN_AGE).any() else None,
                   "min age in": int(tr[tr >= MIN_AGE].min()) if (tr >= MIN_AGE).any() else None,
                   "GBM best_iter": C[k][3]}
    R = {n: p2.summarize(df, P[n]) | e1.extra_scores(df, P[n]) for n in P}
    S = subsets(df)
    BM = {}
    for c, b in COMPARE:
        row = {}
        for f in FOLDS[:3]:
            h, v = split(df, f)
            m = v.train_n.isin(set(h.train_n)).to_numpy()
            row[f"{f.name} warm"] = boot(v[m], P[c][f.name][m], P[b][f.name][m])
        for f in [FOLDS[3], *CS_FOLDS]:
            row[f.name] = boot(V[f.name], P[c][f.name], P[b][f.name])
        for sname in ("F1_core", "F3_core", "F2_core", "F1_709", "F3_709", "F2_709", "F4_709"):
            f, m = S[sname]
            if m.any():
                row[sname] = boot(V[f.name][m], P[c][f.name][m], P[b][f.name][m])
        row["better/worse"] = f"{sum(v.endswith('✓') for v in row.values())}/{sum(v.endswith('✗') for v in row.values())}"
        BM[f"{c} − {b}"] = row

    # test-period exposure (aggregates only): fit at the real cutoff, predict test.csv
    test = load("test")
    cut = "2026-03-01"
    mt = H14Blend().fit(df, cut)
    b3t, gt, aget = mt.components(df, test, cut)
    pt = blend(b3t, gt, aget)
    w = 1 / test.n_segments.to_numpy()
    grp = test.train_n.map(lambda t: "27/28" if t in (27, 28) else ("709/710" if t in (709, 710) else "731-734")).to_numpy()
    EXPO = {g: {"trip weight share": round(w[grp == g].sum() / w.sum(), 3),
                "gated in": bool((aget[grp == g] >= MIN_AGE).all()),
                "mean B3": round(float(np.clip(b3t[grp == g], 0, None).mean()), 4),
                "mean H14": round(float(pt[grp == g].mean()), 4)} for g in ("731-734", "709/710", "27/28")}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t_all

    tab = pd.DataFrame(R).T
    cols = ["F1_all", "F3_all", "F2_all", "F2_warm", "mean3_warm", "F4_all", "F4_GQ", "CSR_all", "CSQZ_pool", "CSQB_pool",
            "F1_core", "F3_core", "F2_core", "F4_core", "F3_709", "F2_709", "F4_709", "F1_hol", "F1_norm"]
    L = ["", "## 2. Results (calendar v2)", "",
         f"`scripts/run_phase3_h14.py` at git `{sha}`{' (+uncommitted src changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s, peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs, LightGBM num_threads=2. α = {ALPHA}, MIN_AGE = {MIN_AGE} d.",
         f"Deterministic rerun (GBM refit) identical: **{det}**. Gated-out rows bit-identical to B3 on all {len(V)} folds/scenarios: **{ident}**. "
         f"GBM's internal B3 equals the champion's predictions: **{b3_same}**.",
         "Sign convention: CI of WRMSE(candidate) − WRMSE(base). Negative = better. ✓ = CI < 0, ✗ = CI > 0. "
         "`G_resid` and `H14_nogate` are reference/diagnostic only. `B3_h56+H11b` is shown for reference.", "",
         "### Scores (official WRMSE)", "", tab[cols].round(4).to_markdown(), "",
         "### Paired trip bootstrap (95%; main folds on warm rows)", "", pd.DataFrame(BM).T.to_markdown(), "",
         "### Gate partition per fold (scored trains)", "", pd.DataFrame(part).T.to_markdown(), "",
         "### Test-period exposure (aggregates only; model fitted on all history < 2026-03-01)", "",
         pd.DataFrame(EXPO).T.to_markdown(), ""]
    with open(ROOT / "reports" / "phase3_h14.md", "a") as fh:
        fh.write("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    cfgs = {"G_resid": {"params": {}, "target": "resid_b3", "calendar": "v2"},
            "H14": {"alpha": ALPHA, "min_age": MIN_AGE, "gbm": "G_resid default", "calendar": "v2"},
            "H14_nogate": {"alpha": ALPHA, "min_age": None, "gbm": "G_resid default", "calendar": "v2"}}
    hyp = {"G_resid": "H14 component (reference)", "H14": "H14", "H14_nogate": "H14 (diagnostic)"}
    rows = [{"exp_id": f"E{len(old) + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": hyp[n], "git_sha": sha + ("+dirty" if dirty else ""),
             "model": "LightGBM-stacked" if n == "G_resid" else "B3+G_resid blend", "config": json.dumps(cfgs[n]),
             "protocol_version": "v3", "seed": 0, "runtime_s": round(wall, 1), "peak_rss_mb": round(peak), "decision": "", "notes": ""}
            | {k: round(v, 5) for k, v in R[n].items() if k in old.columns}
            for i, n in enumerate(["G_resid", "H14", "H14_nogate"], start=1)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    for n in R:
        print(f"{n:12s} m3w={R[n]['mean3_warm']:.4f} F1={R[n]['F1_all']:.4f} F3={R[n]['F3_all']:.4f} F2w={R[n]['F2_warm']:.4f} "
              f"F4={R[n]['F4_all']:.4f} F4GQ={R[n]['F4_GQ']:.4f} CSR={R[n]['CSR_all']:.4f} CSQZ={R[n]['CSQZ_pool']:.4f}")
    print(f"det={det} ident={ident} b3_same={b3_same} wall={wall:.0f}s peak={peak:.0f}MB")


if __name__ == "__main__":
    main()
