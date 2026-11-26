"""TASK-021 runner (reports/v6_t021.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v6_t021.py [--dry]
"""

from __future__ import annotations

import datetime as dt
import gc
import json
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
from run_v4_t005 import rss_mb  # noqa: E402

from ady import finalists_v6 as L  # noqa: E402
from ady.ramadan import is_ramadan  # noqa: E402
from ady.direct_horizon import m3a  # noqa: E402
from ady.baselines import b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.combine_v5 import d1  # noqa: E402
from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB = 0.05, 2000
TEST_CUT = "2026-03-01"
WARM = ("F1", "F3", "F2")
NEW = L.CONFIGS
REFS = ("Q1", "D1")
PREDS = ROOT / "logs" / "v6_t021_preds.npz"
Q1_SAVED = ROOT / "logs" / "v6_t016_preds.npz"


def main():
    dry = "--dry" in sys.argv  # 2 scenarios: plumbing check only, nothing written, no scores printed
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    sc = [(f.name, *split(df, f), f.cutoff) for f in p2.ALL_FOLDS] + [("test", df, test, TEST_CUT)]
    if dry:
        sc = [s for s in sc if s[0] in ("F4", "test")]
    V = {k: r for k, _, r, _ in sc}
    Hh = {k: h for k, h, _, _ in sc}
    cut = {k: c for k, _, _, c in sc}
    P = {"B3_h56": {k: np.clip(b3_level_profile(Hh[k], V[k], cut[k], {"half_life": 56}), 0, None) for k in V},
         "D1": {k: d1(Hh[k], V[k], cut[k]) for k in V}, "M3a": {k: m3a(Hh[k], V[k], cut[k]) for k in V}}
    z16 = np.load(Q1_SAVED)
    z18, z19, z20 = (np.load(ROOT / "logs" / f"v6_t0{t}_preds.npz") for t in (18, 19, 20))
    P["Q1"] = {}
    P |= {n: {} for n in NEW}
    info, gate_log, q1diff = {}, {}, {}
    for key, hist, rows, c in sc:
        ts = time.perf_counter()
        m = L.fit(hist, c, rounds=20 if dry else L.ROUNDS)
        out = m.predict(hist, rows, c)
        if not dry:  # every component must equal its source task's saved predictions
            g27 = rows.train_n.isin((27, 28)).to_numpy()
            q1diff[key] = {
                "Q1 vs T016": float(np.max(np.abs(out["Q1"] - z16[f"Q1_poisson_gated|{key}"]))),
                "T4 vs T018": float(np.max(np.abs(out["T4"] - z18[f"T4_multi_hl_pois|{key}"]))),
                "L1 vs T019": float(np.max(np.abs(out["L1"] - z19[f"L1_lgbm_l2|{key}"]))),
                "F2 27/28 vs T020 RM2": float(np.max(np.abs(out["F2_ens_ram27"][g27] - z20[f"RM2_ram_qebele|{key}"][g27]),
                                                     initial=0.0))}
        for n in ("Q1", *NEW):
            p = out[n]
            assert len(p) == len(rows) and np.isfinite(p).all() and (p >= 0).all(), (n, key)
            P[n][key] = p
        info[key] = {"best_iter": m.best_iter, "s": round(time.perf_counter() - ts, 1)}
        gate_log[key] = {"gate": sorted(int(t) for t in m.gate)}
        print(f"{key} {info[key]} gates {gate_log[key]} rss {rss_mb():.0f} MB", file=sys.stderr, flush=True)
        del m
        gc.collect()
        assert rss_mb() < 1000, rss_mb()
    if dry:
        print(f"dry ok in {time.perf_counter() - t0:.0f}s, rss {rss_mb():.0f} MB")
        return
    worst = {c: max(d[c] for d in q1diff.values()) for c in next(iter(q1diff.values()))}
    assert max(worst.values()) <= 1e-12, worst
    np.savez(PREDS, **{f"{n}|{k}": a for n in NEW for k, a in P[n].items()})

    days = {k: (V[k].trip_date - pd.Timestamp(cut[k])).dt.days.to_numpy() for k in V}
    warm = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    q = {k: V[k].train_n.isin((709, 710)).to_numpy() for k in V}
    sub = {f"{f}_warm": (f, warm[f]) for f in WARM} | {
        "F1_early": ("F1", days["F1"] < EARLY_DAYS), "F1_late": ("F1", days["F1"] >= EARLY_DAYS),
        "F3_late": ("F3", days["F3"] >= EARLY_DAYS), "F2_late": ("F2", days["F2"] >= EARLY_DAYS),
        **{f"{f.name}_core": (f.name, V[f.name].train_n.isin(CORE_TRAINS).to_numpy()) for f in FOLDS},
        **{f"{f}_709": (f, q[f]) for f in ("F1", "F3", "F2", "F4")},
        "F4_all": ("F4", np.ones(len(V["F4"]), bool)), "F4_27_28": ("F4", V["F4"].train_n.isin((27, 28)).to_numpy()),
        "CSR_all": ("CSR", np.ones(len(V["CSR"]), bool)),
        "F4_27_28_Feb18_28": ("F4", (V["F4"].train_n.isin((27, 28)) & (V["F4"].trip_date >= "2026-02-18")).to_numpy())}
    pools = {"CSQZ_pool": [f.name for f in CS_FOLDS if "QZ" in f.name],
             "CSQB_pool": [f.name for f in CS_FOLDS if "QB" in f.name],
             "late_pool": [f"{f}|late" for f in WARM], "core_late_pool": [f"{f}|corelate" for f in WARM],
             "late_pool_no_ramadan": [f"{f}|lateNR" for f in WARM]}

    def pool_parts(key, x):
        out_v, out_p = [], []
        for k in pools[key]:
            if k.endswith(("|late", "|corelate", "|lateNR")):
                f = k.split("|")[0]
                m = days[f] >= EARLY_DAYS
                if k.endswith("|lateNR"):
                    m = m & ~is_ramadan(V[f].trip_date)
                if k.endswith("|corelate"):
                    m = m & V[f].train_n.isin(CORE_TRAINS).to_numpy()
                out_v.append(V[f][m].assign(trip_id=f + "_" + V[f][m].trip_id.astype(str)))
                out_p.append(P[x][f][m])
            else:
                out_v.append(V[k].assign(trip_id=k + "_" + V[k].trip_id.astype(str)))
                out_p.append(P[x][k])
        return pd.concat(out_v), np.concatenate(out_p)

    def ci(a, key, b):
        if key in pools:
            val, pa = pool_parts(key, a)
            _, pb = pool_parts(key, b)
        else:
            k, m = sub[key]
            val, pa, pb = V[k][m], P[a][k][m], P[b][k][m]
        return boot(val, pa, pb, ALPHA, NB)

    S = {}
    for n in P:
        preds = {f.name: P[n][f.name] for f in p2.ALL_FOLDS}
        r = p2.summarize(df, preds) | e1.extra_scores(df, preds)
        for key, (k, m) in sub.items():
            v = V[k]
            r[key] = weighted_rmse(v.occupancy.to_numpy()[m], P[n][k][m], v.n_segments.to_numpy()[m])
        for pk in ("late_pool", "core_late_pool", "late_pool_no_ramadan"):
            val, pp = pool_parts(pk, n)
            r[pk] = weighted_rmse(val.occupancy.to_numpy(), pp, val.n_segments.to_numpy())
        S[n] = r
    keys = [*sub, *pools]
    BM = {f"{n} vs {b}": {k: ci(n, k, b) for k in keys} for n in NEW for b in REFS}

    w = 1 / test.n_segments.to_numpy()
    priv = days["test"] >= EARLY_DAYS
    tx = {}
    for n in NEW:
        a, b, q1t = P[n]["test"], P["D1"]["test"], P["Q1"]["test"]
        tx[n] = {"rms_diff_vs_Q1_all": float(np.sqrt(np.average((a - q1t) ** 2, weights=w))),
                 "rms_diff_vs_Q1_private": float(np.sqrt(np.average((a - q1t)[priv] ** 2, weights=w[priv]))),
                 "pearson_vs_D1_all": float(np.corrcoef(a, b)[0, 1]),
                 "pearson_vs_D1_private": float(np.corrcoef(a[priv], b[priv])[0, 1]),
                 "rms_diff_vs_D1_private": float(np.sqrt(np.average((a - b)[priv] ** 2, weights=w[priv]))),
                 "rms_diff_vs_D1_public": float(np.sqrt(np.average((a - b)[~priv] ** 2, weights=w[~priv]))),
                 "mean_pred_private": float(np.average(a[priv], weights=w[priv])),
                 "mean_pred_D1_private": float(np.average(b[priv], weights=w[priv]))}
    td = test.trip_date
    per = np.select([td < "2026-03-20", td < "2026-04-01", td.dt.month == 4, td.dt.month == 5], ["Mar01-19", "Mar20-31", "Apr", "May"], "Jun")
    g27t = test.train_n.isin((27, 28)).to_numpy()
    pair = pd.DataFrame({"period": per[g27t]} | {n: P[n]["test"][g27t] for n in ("D1", "Q1", *NEW)}).groupby("period").mean() \
        .reindex(["Mar01-19", "Mar20-31", "Apr", "May", "Jun"]).round(4)
    grp = np.select([test.train_n.isin((27, 28)), q["test"]], ["27/28", "709/710"], "731-734")
    expo = pd.DataFrame({"group": grp, "month": test.trip_date.dt.month.to_numpy()} | {n: P[n]["test"] for n in P}) \
        .groupby(["group", "month"]).mean().round(4)
    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_late", "late_pool", "late_pool_no_ramadan", "core_late_pool",
            "F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709", "F4_all", "F4_27_28", "F4_27_28_Feb18_28",
            "CSR_all", "CSQZ_pool", "CSQB_pool"]
    table = pd.DataFrame(S).loc[cols, ["B3_h56", "D1", "M3a", "Q1", *NEW]].astype(float).round(4)
    total, peak = time.perf_counter() - t0, rss_mb()
    sections = [("Scores (official WRMSE)", table),
                ("Paired trip bootstrap 95% CI, WRMSE(a) - WRMSE(b); check = below 0, cross = above", pd.DataFrame(BM)),
                ("Test 27/28 mean prediction by period (no labels)", pair),
                ("best_iter (3 seeds per family), seconds and gate per scenario",
                 pd.DataFrame({k: info[k] | gate_log[k] for k in info}).T),
                ("Test exposure vs D1 (no labels); private = horizon >= 46", pd.DataFrame(tx).round(5)),
                ("Test mean prediction by group and month (no labels)", expo)]
    head = (f"`scripts/run_v6_t021.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s, peak RSS {peak:.0f} MB. "
            f"Component re-fits vs saved predictions, max |diff| over all scenarios: {worst}.")
    with open(ROOT / "reports" / "v6_t021.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    n0 = int(old.exp_id.str.slice(1, 4).astype(int).max())
    rows = [{"exp_id": f"E{n0 + 1 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T021", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"final-{n}",
             "config": json.dumps({"config": n, "features": "P2", "calendar": "v2"}),
             "protocol_version": "v3", "seed": "0,1,2", "runtime_s": round(total, 1), "peak_rss_mb": round(peak),
             "notes": "reports/v6_t021.md", "decision": "pending AGY review"}
            | {k: round(float(v), 5) for k, v in S[n].items() if k in old.columns} for i, n in enumerate(NEW)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
