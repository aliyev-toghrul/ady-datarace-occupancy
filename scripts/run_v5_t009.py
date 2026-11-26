"""TASK-009 runner (reports/v5_t009.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v5_t009.py [--dry]
"""

from __future__ import annotations

import datetime as dt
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

from ady.baselines import b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.features_v2 import H17B  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.season import route_season  # noqa: E402
from ady.validation import CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB, TEST_CUT = 0.01, 2000, "2026-03-01"
WARM = ("F1", "F3", "F2")
CONFIGS = {"C1a": H17B | {"young_loc": "wmedian"}, "C1b": H17B | {"young_loc": "huber"},
           "C2a": H17B | {"season709": "route"}, "C2b": H17B | {"season709": "route+gq"}}
QZ = [f.name for f in CS_FOLDS if "QZ" in f.name]
QB = [f.name for f in CS_FOLDS if "QB" in f.name]


def main():
    dry = "--dry" in sys.argv  # scoring-code check: H17b stands in for every config; nothing is written
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    cut = {f.name: f.cutoff for f in p2.ALL_FOLDS} | {"test": TEST_CUT}
    V, Hh = {"test": test}, {"test": df}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)

    def run(cfg):
        return {k: np.clip(b3_level_profile(Hh[k], V[k], cut[k], cfg), 0, None) for k in V}

    P = {"B3_h56": run({"half_life": 56}), "H17b": run(H17B)}
    WALL = {}
    for n, cfg in CONFIGS.items():  # all configs run before anything is scored
        t = time.perf_counter()
        P[n] = P["H17b"] if dry else run(cfg)
        WALL[n] = time.perf_counter() - t
    if not dry:
        again = {n: run(cfg) for n, cfg in CONFIGS.items()}
        diff = {n: float(max(np.max(np.abs(again[n][k] - P[n][k])) for k in V)) for n in CONFIGS}
        np.savez(ROOT / "logs" / "v5_t009_preds.npz", **{f"{n}|{k}": a for n in CONFIGS for k, a in P[n].items()})
        assert max(diff.values()) <= 1e-12, diff
        for n in ("C1a", "C1b"):
            for k in (*WARM, *QB):
                assert np.array_equal(P[n][k], P["H17b"][k]), (n, k)

    days = {k: (V[k].trip_date - pd.Timestamp(cut[k])).dt.days.to_numpy() for k in V}
    warm = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    q = {k: V[k].train_n.isin((709, 710)).to_numpy() for k in V}
    month = {k: V[k].trip_date.dt.month.to_numpy() for k in V}
    f1_apr_jun = q["F1"] & np.isin(month["F1"], (4, 5, 6))
    sub = {f"{f}_warm": (f, warm[f]) for f in WARM} | {
        "F1_early": ("F1", days["F1"] < EARLY_DAYS), "F4_all": ("F4", np.ones(len(V["F4"]), bool)),
        "F4_GQ": ("F4", V["F4"].train_n.isin((27, 28)).to_numpy()),
        **{f"{k}_all": (k, np.ones(len(V[k]), bool)) for k in ("CSR", *QZ)},
        **{f"{k}_late": (k, days[k] >= EARLY_DAYS) for k in ("CSR", *QZ)},
        "F1_709_Mar": ("F1", q["F1"] & (month["F1"] == 3)), "F2_709": ("F2", q["F2"]),
        "F1_709_AprJun": ("F1", f1_apr_jun), "F1_warm_ex709AprJun": ("F1", warm["F1"] & ~f1_apr_jun),
        "F3_709": ("F3", q["F3"]), "F4_709": ("F4", q["F4"])}
    pools = {"CSQZ_pool": QZ, "CSQB_pool": QB}

    def wr(n, k, m):
        v = V[k]
        return weighted_rmse(v.occupancy.to_numpy()[m], P[n][k][m], v.n_segments.to_numpy()[m])

    def ci(n, key, ref="H17b", by_date=False):
        if key in pools:
            ks = pools[key]
            val = pd.concat([V[k].assign(trip_id=k + "_" + V[k].trip_id.astype(str)) for k in ks])
            a, b = (np.concatenate([P[x][k] for k in ks]) for x in (n, ref))
        else:
            k, m = sub[key]
            val, a, b = V[k][m], P[n][k][m], P[ref][k][m]
            if by_date:
                val = val.assign(trip_id=val.trip_date)
        return boot(val, a, b, ALPHA, NB)

    R = {}
    for n in P:
        preds = {f.name: P[n][f.name] for f in p2.ALL_FOLDS}
        r = p2.summarize(df, preds) | e1.extra_scores(df, preds)
        for key, (k, m) in sub.items():
            r.setdefault(key, wr(n, k, m))
        R[n] = r
    keys = [*sub, *pools]
    BM = {n: {k: ci(n, k) for k in keys} | {f"{k} (date-clustered)": ci(n, k, by_date=True)
                                            for k in ("F1_709_Mar", "F2_709")} for n in CONFIGS}
    c1pair = ci("C1b", "F4_GQ", ref="C1a")

    below, above = (lambda s: s.endswith("✓")), (lambda s: s.endswith("✗"))
    verdict = {}
    for n in ("C1a", "C1b"):
        b = BM[n]
        guard = [f"{k}_{s}" for k in ("CSR", *QZ) for s in ("all", "late")] + ["CSQZ_pool"]
        bad = [k for k in guard if above(b[k])]
        v = "SLOT2" if below(b["F4_GQ"]) and not bad else "REJECT"
        verdict[n] = {"F4_GQ below 0": below(b["F4_GQ"]), "guard CIs above 0": str(bad), "verdict": v}
    for n in ("C2a", "C2b"):
        b = BM[n]
        nb = sum(below(b[f"{k}_warm"]) for k in WARM)
        nw = sum(above(b[f"{k}_warm"]) for k in WARM)
        gq_ok = n == "C2a" or not above(b["F4_GQ"])
        promote = R[n]["mean3_warm"] <= 0.1013 and nb >= 2 and nw == 0 and gq_ok
        c = {"F2_709 below 0": below(b["F2_709"]), "F1_709_Mar below 0": below(b["F1_709_Mar"]),
             "date-clustered not above 0": not (above(b["F2_709 (date-clustered)"]) or above(b["F1_709_Mar (date-clustered)"])),
             "F3,F2 warm not above 0": not (above(b["F3_warm"]) or above(b["F2_warm"])),
             "F1 warm ok (full or ex 709 Apr-Jun)": not above(b["F1_warm"]) or not above(b["F1_warm_ex709AprJun"]),
             "F4_GQ ok": gq_ok}
        v = "PROMOTE" if promote else ("SLOT2" if all(c.values()) else "REJECT")
        verdict[n] = c | {"mean3_warm<=.1013": R[n]["mean3_warm"] <= 0.1013, "warm below/above": f"{nb}/{nw}", "verdict": v}
    q1 = [n for n in ("C1a", "C1b") if verdict[n]["verdict"] != "REJECT"]
    pick = ("C1b" if below(c1pair) else "C1a") if len(q1) == 2 else (q1[0] if q1 else None)

    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F4_all", "F4_GQ", "F4_GQ_bias", "CSR_all",
            "CSR_late", "CSQZ_pool", *[f"{k}_{s}" for k in QZ for s in ("all", "late")], "CSQB_pool",
            "F1_709_Mar", "F2_709", "F1_709_AprJun", "F1_warm_ex709AprJun", "F3_709", "F4_709", "F1_709"]
    table = pd.DataFrame(R).loc[cols, ["B3_h56", "H17b", *CONFIGS]].astype(float).round(4)
    bias = {}
    for n in ("H17b", "C2a", "C2b"):
        for key in ("F1_709_Mar", "F2_709", "F1_709_AprJun", "F3_709", "F4_709"):
            k, m = sub[key]
            bias.setdefault(n, {})[key] = float(np.average(P[n][k][m] - V[k].occupancy.to_numpy()[m],
                                                           weights=1 / V[k].n_segments.to_numpy()[m]))
    S = route_season(df, TEST_CUT).round(4).rename("S").to_frame().rename_axis("month of year").T
    grp = np.where(test.train_n.isin((27, 28)), "27/28", np.where(q["test"], "709/710", "731-734"))
    m = grp != "731-734"
    expo = pd.DataFrame({"group": grp[m], "month": test.trip_date.dt.month.to_numpy()[m]}
                        | {n: P[n]["test"][m] for n in ("H17b", "C1a", "C1b", "C2a", "C2b")}).groupby(
        ["group", "month"]).mean().round(4)
    w = 1 / test.n_segments.to_numpy()
    tx = {n: {"rms_diff_vs_H17b": float(np.sqrt(np.average((P[n]["test"] - P["H17b"]["test"]) ** 2, weights=w))),
              "pearson_vs_H17b": float(np.corrcoef(P[n]["test"], P["H17b"]["test"])[0, 1])} for n in CONFIGS}
    total, peak = time.perf_counter() - t0, rss_mb()
    if dry:
        print(f"dry run ok: {len(table)} score rows, {len(verdict)} verdicts, peak RSS {peak:.0f} MB, pick {pick}")
        return

    sections = [
        ("Scores (official WRMSE)", table),
        ("Paired bootstrap 99% CI, WRMSE(model) - WRMSE(H17b); check = below 0, cross = above", pd.DataFrame(BM)),
        ("Verdict checks", pd.DataFrame(verdict)),
        ("Bias (pred - actual)", pd.DataFrame(bias).round(4)),
        ("Season index S at the test cutoff", S),
        ("Test mean prediction by group and month (no labels)", expo),
        ("Test exposure", pd.DataFrame(tx).round(5)),
    ]
    head = (f"`scripts/run_v5_t009.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s, peak RSS {peak:.0f} MB. Max |refit - first|: "
            f"{diff}. C1 equals H17b bit-for-bit on F1/F3/F2 and CS-QB (asserted). Paired C1b - C1a F4_GQ CI: {c1pair}. "
            f"C1 pick by the fixed rule: {pick}. Second-process rerun left to the CDO.")
    with open(ROOT / "reports" / "v5_t009.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 77, len(old)
    rows = [{"exp_id": f"E{78 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T009", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"B3+H17b+{n}",
             "config": json.dumps(CONFIGS[n] | {"calendar": "v2"}), "protocol_version": "v3", "seed": 0,
             "runtime_s": round(WALL[n], 1), "peak_rss_mb": round(peak),
             "decision": verdict[n]["verdict"] + " (builder rule output; pending CDO eval)", "notes": "reports/v5_t009.md"}
            | {k: round(float(v), 5) for k, v in R[n].items() if k in old.columns} for i, n in enumerate(CONFIGS)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
