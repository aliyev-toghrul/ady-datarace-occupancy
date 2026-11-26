"""TASK-020 runner (reports/v6_t020.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v6_t020.py [--dry]
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase2 as p2  # noqa: E402
import run_phase3_exp1 as e1  # noqa: E402
from run_phase3_exp2 import boot  # noqa: E402
from run_v4_t005 import rss_mb  # noqa: E402

from ady import ramadan as R  # noqa: E402
from ady.baselines import b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.combine_v5 import d1  # noqa: E402
from ady.data import load  # noqa: E402
from ady.direct_horizon import m3a  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB = 0.05, 2000
TEST_CUT = "2026-03-01"
WARM = ("F1", "F3", "F2")
NEW = R.CONFIGS
REFS = (R.REF, "D1")
PREDS = ROOT / "logs" / "v6_t020_preds.npz"


def main():
    dry = "--dry" in sys.argv  # all scenarios and code paths at 20 rounds; prints no score, writes nothing
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    sc = [(f.name, *split(df, f), f.cutoff) for f in p2.ALL_FOLDS] + [("test", df, test, TEST_CUT)]
    V = {k: r for k, _, r, _ in sc}
    Hh = {k: h for k, h, _, _ in sc}
    cut = {k: c for k, _, _, c in sc}
    P = {"B3_h56": {k: np.clip(b3_level_profile(Hh[k], V[k], cut[k], {"half_life": 56}), 0, None) for k in V},
         "D1": {k: np.clip(d1(Hh[k], V[k], cut[k]), 0, None) for k in V},
         "M3a": {k: m3a(Hh[k], V[k], cut[k]) for k in V}}
    P |= {n: {} for n in (R.REF, *NEW)}
    info = {}
    for key, hist, rows, c in sc:
        ts = time.perf_counter()
        m = R.Models().fit(hist, c, **({"rounds": 20} if dry else {}))
        for n, p in m.predict(hist, rows, c).items():
            assert len(p) == len(rows) and np.isfinite(p).all() and (p >= 0).all(), (n, key)
            P[n][key] = p
        if key == "test":
            assert m.gate == {731, 732, 733, 734}, m.gate
        info[key] = {"gate": ",".join(map(str, sorted(m.gate))) or "empty",
                     "gated_rows": int(rows.train_n.isin(m.gate).sum())} \
            | {f"{g} {x}": (round(v[x], 4) if x != "years" else str(v[x])) for g, v in m.factors.items()
               for x in ("factor", "raw", "trips", "years")} \
            | {f"best_iter {k}": str(v) for k, v in m.best_iter.items()} \
            | {"ramadan_rows": int((R.is_ramadan(rows.trip_date) & rows.train_n.isin((27, 28, 709, 710))).sum())}
        print(f"{key} {time.perf_counter() - ts:.0f}s rss {rss_mb():.0f} MB", file=sys.stderr, flush=True)
        del m
        gc.collect()
        assert rss_mb() < 1000, rss_mb()
    if not dry:
        np.savez(PREDS, **{f"{n}|{k}": a for n in (R.REF, *NEW) for k, a in P[n].items()})

    days = {k: (V[k].trip_date - pd.Timestamp(cut[k])).dt.days.to_numpy() for k in V}
    warm = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    q = {k: V[k].train_n.isin((709, 710)).to_numpy() for k in V}
    sub = {f"{f}_warm": (f, warm[f]) for f in WARM} | {
        "F1_early": ("F1", days["F1"] < EARLY_DAYS), "F1_late": ("F1", days["F1"] >= EARLY_DAYS),
        "F3_late": ("F3", days["F3"] >= EARLY_DAYS), "F2_late": ("F2", days["F2"] >= EARLY_DAYS),
        **{f"{f.name}_core": (f.name, V[f.name].train_n.isin(CORE_TRAINS).to_numpy()) for f in FOLDS},
        **{f"{f}_709": (f, q[f]) for f in ("F1", "F3", "F2", "F4")},
        "F1_709_Mar": ("F1", q["F1"] & (V["F1"].trip_date.dt.month == 3).to_numpy()),
        "F1_709_AprJun": ("F1", q["F1"] & V["F1"].trip_date.dt.month.isin((4, 5, 6)).to_numpy()),
        "F4_all": ("F4", np.ones(len(V["F4"]), bool)), "F4_27_28": ("F4", V["F4"].train_n.isin((27, 28)).to_numpy()),
        "F4_27_28_Feb1_17": ("F4", V["F4"].train_n.isin((27, 28)).to_numpy() & ~R.is_ramadan(V["F4"].trip_date)),
        "F4_27_28_Feb18_28": ("F4", V["F4"].train_n.isin((27, 28)).to_numpy() & R.is_ramadan(V["F4"].trip_date)),
        "F1_early_709": ("F1", q["F1"] & (days["F1"] < EARLY_DAYS)),
        "CSR_all": ("CSR", np.ones(len(V["CSR"]), bool))}
    core = {f: V[f].train_n.isin(CORE_TRAINS).to_numpy() for f in WARM}
    parts = {k: [v] for k, v in sub.items()}
    parts |= {"CSQZ_pool": [(f.name, np.ones(len(V[f.name]), bool)) for f in CS_FOLDS if "QZ" in f.name],
              "CSQB_pool": [(f.name, np.ones(len(V[f.name]), bool)) for f in CS_FOLDS if "QB" in f.name],
              "late_pool": [(f, days[f] >= EARLY_DAYS) for f in WARM],
              "core_late_pool": [(f, core[f] & (days[f] >= EARLY_DAYS)) for f in WARM]}
    parts = {k: [(f, m) for f, m in v if m.any()] for k, v in parts.items()}

    def arrays(key, a, by_date):
        vals, preds = [], []
        for f, m in parts[key]:
            v = V[f][m]
            unit = v.trip_date.astype(str) if by_date else v.trip_id.astype(str)
            vals.append(v.assign(trip_id=f + "_" + unit))
            preds.append(P[a][f][m])
        return pd.concat(vals), np.concatenate(preds)

    def ci(a, key, b, by_date=False):
        val, pa = arrays(key, a, by_date)
        return boot(val, pa, arrays(key, b, by_date)[1], ALPHA, NB)

    def score(n, key):
        val, p = arrays(key, n, False)
        return weighted_rmse(val.occupancy.to_numpy(), p, val.n_segments.to_numpy())

    S = {}
    for n in P:
        preds = {f.name: P[n][f.name] for f in p2.ALL_FOLDS}
        S[n] = p2.summarize(df, preds) | e1.extra_scores(df, preds) | {k: score(n, k) for k in parts}
    BM = {f"{n} vs {b}": {k: ci(n, k, b) for k in parts} for n in NEW for b in REFS}
    BD = {f"{n} vs {b}": {k: ci(n, k, b, True) for k in parts} for n in NEW for b in REFS}

    w = 1 / test.n_segments.to_numpy()
    priv = days["test"] >= EARLY_DAYS
    wavg = lambda x, m: float(np.average(x[m], weights=w[m]))
    tx = {}
    for n in NEW:
        a, ref, base = P[n]["test"], P[R.REF]["test"], P["D1"]["test"]
        ch = np.abs(a - ref) > 1e-12
        tx[n] = {"pearson_vs_Q1_private": float(np.corrcoef(a[priv], ref[priv])[0, 1]),
                 "rms_diff_vs_Q1_private": wavg((a - ref) ** 2, priv) ** 0.5,
                 "rms_diff_vs_Q1_public": wavg((a - ref) ** 2, ~priv) ** 0.5,
                 "rms_diff_vs_D1_private": wavg((a - base) ** 2, priv) ** 0.5,
                 "weight_share_changed_vs_Q1_private": float(w[ch & priv].sum() / w[priv].sum()),
                 "mean_pred_private": wavg(a, priv), "mean_pred_Q1_private": wavg(ref, priv),
                 "max_pred": float(a.max())}
    grp = np.select([test.train_n.isin((27, 28)), q["test"]], ["27/28", "709/710"], "731-734")
    d = test.trip_date
    period = np.select([d <= "2026-03-19", d <= "2026-03-31", d.dt.month == 4, d.dt.month == 5],
                       ["1 Mar 1-19", "2 Mar 20-31", "3 Apr", "4 May"], "5 Jun")
    expo = pd.DataFrame({"group": grp, "period": period} | {n: P[n]["test"] for n in P}) \
        .groupby(["group", "period"]).mean().round(4)
    pub = {n: {"weight_share_changed_vs_Q1_public": float(w[~priv & (np.abs(P[n]["test"] - P[R.REF]["test"]) > 1e-12)].sum()
                                                         / w[~priv].sum()),
               "mean_pred_public": wavg(P[n]["test"], ~priv), "mean_pred_Q1_public": wavg(P[R.REF]["test"], ~priv)}
           for n in NEW}
    tx = {n: tx[n] | pub[n] for n in NEW}
    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_late", "late_pool",
            "core_late_pool", "F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F1_709_Mar", "F3_709", "F2_709",
            "F4_709", "F1_709_AprJun", "F1_early_709", "F4_all", "F4_27_28", "F4_27_28_Feb1_17", "F4_27_28_Feb18_28", "CSR_all", "CSQZ_pool", "CSQB_pool"]
    table = pd.DataFrame(S).loc[cols, ["D1", R.REF, *NEW]].astype(float).round(4)

    above, below = (lambda s: s.endswith("✗")), (lambda s: s.endswith("✓"))
    guard = ["F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_late", "late_pool",
             "core_late_pool", "F1_709_Mar", "F1_709_AprJun", "F2_709", "F3_709", "F4_709", "F4_all", "F4_27_28",
             "CSR_all", "CSQZ_pool", "CSQB_pool"]
    verdict = {}
    for n in NEW:
        bt, bd = BM[f"{n} vs {R.REF}"], BD[f"{n} vs {R.REF}"]
        gain = {"mean3_warm<=Q1-.001": S[n]["mean3_warm"] <= S[R.REF]["mean3_warm"] - 0.001}
        gain |= {f"{k} below Q1 (trip and date)": below(bt[k]) and below(bd[k])
                 for k in ("F4_27_28", "F4_all", "F1_709_Mar")}
        bad = [k for k in guard if above(bt[k])] + [f"{k} (date)" for k in guard if above(bd[k])]
        verdict[n] = gain | {"guard CIs above Q1": ", ".join(bad) or "none",
                             "verdict": "CANDIDATE" if any(gain.values()) and not bad else "REJECT"}
    cands = [n for n in NEW if verdict[n]["verdict"] == "CANDIDATE"]
    chosen = min(cands, key=lambda n: S[n]["mean3_warm"]) if cands else None

    total, peak = time.perf_counter() - t0, rss_mb()
    if dry:
        print(f"dry ok in {total:.0f}s, rss {peak:.0f} MB, table {table.shape}")
        print(pd.DataFrame(info).T.fillna("-")[["gate", "gated_rows", "ramadan_rows", "709/710 factor", "709/710 trips", "27/28 factor", "27/28 trips"]].to_string())
        return
    z = np.load(ROOT / "logs" / "v6_t016_preds.npz")  # the Q1 reference must be TASK-016's Q1
    checks = {"Q1 vs saved T016 Q1, max |diff|": float(max(np.abs(P[R.REF][k] - z[f"{R.REF}|{k}"]).max() for k in V))}
    assert max(checks.values()) <= 1e-12, checks
    sections = [
        ("Scores (official WRMSE)", table),
        ("Paired trip bootstrap 95% CI, WRMSE(a) - WRMSE(b); check = below 0, cross = above", pd.DataFrame(BM)),
        ("Paired date-clustered bootstrap 95% CI", pd.DataFrame(BD)),
        ("Verdict checks (builder rule from §1)", pd.DataFrame(verdict)),
        ("Gates, Ramadan factors and best_iter per scenario", pd.DataFrame(info).T.fillna("-").T),
        ("Test exposure (no labels); private = horizon >= 46", pd.DataFrame(tx).round(5)),
        ("Test mean prediction by group and month (no labels)", expo)]
    head = (f"`scripts/run_v6_t020.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s, peak RSS {peak:.0f} MB. Checks: {checks}. "
            f"**Chosen by the fixed rule: {chosen}.**")
    with open(ROOT / "reports" / "v6_t020.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert old.exp_id.iloc[-1].startswith("E113"), old.exp_id.iloc[-1]
    rows = [{"exp_id": f"E{114 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T020", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"ramadan-{n}",
             "config": json.dumps({"ramadan": R.RAMADAN, "m": [R.M_QEB, R.M_OWN], "break_weight": R.BREAK_WEIGHT, "calendar": "v2"}),
             "protocol_version": "v3", "seed": "0,1,2", "runtime_s": round(total, 1), "peak_rss_mb": round(peak),
             "notes": "reports/v6_t020.md",
             "decision": verdict[n]["verdict"] + (" chosen" if n == chosen else "") + " (builder rule; pending AGY)"}
            | {k: round(float(v), 5) for k, v in S[n].items() if k in old.columns} for i, n in enumerate(NEW)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
