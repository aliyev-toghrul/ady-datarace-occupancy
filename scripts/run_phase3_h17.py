"""H17: young daily trains use their own level (H17a) and own dow contrast (H17b). Calendar v2.

Pre-registered in reports/phase3_h17.md §1. Usage: uv run python scripts/run_phase3_h17.py
Appends §2 to reports/phase3_h17.md and ledger rows E064/E065. Deterministic, B3 only.
Aborts before writing anything if a non-gated prediction differs from B3.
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

from ady.baselines import _trip_table, b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402
from ady.young import young_daily  # noqa: E402

assert CALENDAR_VERSION == "v2"
H = {"half_life": 56}
CONFIGS = {"B3_h56": H, "H17a": H | {"young_ml": 0}, "H17b": H | {"young_ml": 0, "young_mf": 1}}
ALPHA, NB = 0.025, 2000  # Bonferroni k=2 -> 97.5% CI
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
GQ = (27, 28)


def predict_all(df, cfg):
    out = {}
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        p = b3_level_profile(hist, val, f.cutoff, cfg)
        assert len(p) == len(val) and np.isfinite(p).all()
        out[f.name] = np.clip(p, 0, None)
    return out


def wbias(v, p, m):
    return float(np.average(p[m] - v.occupancy.to_numpy()[m], weights=1 / v.n_segments.to_numpy()[m])) if m.any() else float("nan")


def main() -> None:
    df = load("train")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts", "tests"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    t0 = time.perf_counter()
    V, Hh, GATE = {}, {}, {}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)
        GATE[f.name] = sorted(int(x) for x in young_daily(_trip_table(Hh[f.name]), Hh[f.name], f.cutoff))
    GATE["test"] = sorted(int(x) for x in young_daily(_trip_table(df), df, TEST_CUT))
    assert GATE["test"] == [27, 28] and GATE["F4"] == [27, 28], GATE
    scored_gated = {k: sorted(set(GATE[k]) & set(V[k].train_n)) for k in V}
    for k in ("F1", "F3", "F2", *[f.name for f in CS_FOLDS if "QB" in f.name]):
        assert not scored_gated[k], (k, scored_gated[k])

    P = {n: predict_all(df, c) for n, c in CONFIGS.items()}
    champ = e1.predict_all(df, None)
    same_champ = all(np.array_equal(P["B3_h56"][k], champ[k]) for k in champ)
    assert same_champ
    ident = {}
    for c in ("H17a", "H17b"):
        for k in V:
            g = V[k].train_n.isin(GATE[k]).to_numpy()
            assert np.array_equal(P[c][k][~g], P["B3_h56"][k][~g]), f"ABORT: non-gated differs {c} {k}"
        ident[c] = {k: bool(np.array_equal(P[c][k], P["B3_h56"][k])) for k in V}
    for c in ("H17a", "H17b"):
        for k in ("F1", "F3", "F2", *[f.name for f in CS_FOLDS if "QB" in f.name]):
            assert ident[c][k], f"ABORT: {c} {k} not bit-identical"
    det = all(all(np.array_equal(predict_all(df, CONFIGS[n])[k], P[n][k]) for k in P[n]) for n in ("H17a", "H17b"))

    R = {n: p2.summarize(df, P[n]) | e1.extra_scores(df, P[n]) for n in P}
    S = subsets(df)

    def late(k):
        return ((V[k].trip_date - pd.Timestamp(next(f for f in p2.ALL_FOLDS if f.name == k).cutoff)).dt.days >= EARLY_DAYS).to_numpy()

    def pooled(names, a, b):
        return (pd.concat([V[k] for k in names]), np.concatenate([P[a][k] for k in names]),
                np.concatenate([P[b][k] for k in names]))

    gq4 = V["F4"].train_n.isin(GQ).to_numpy()
    qz = [f.name for f in CS_FOLDS if "QZ" in f.name]
    qb = [f.name for f in CS_FOLDS if "QB" in f.name]
    BM = {}
    for c in ("H17a", "H17b"):
        row = {}
        for f in FOLDS[:3]:
            m = V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy()
            row[f"{f.name}_warm"] = boot(V[f.name][m], P[c][f.name][m], P["B3_h56"][f.name][m], ALPHA, NB)
        row["F4_all"] = boot(V["F4"], P[c]["F4"], P["B3_h56"]["F4"], ALPHA, NB)
        row["F4_GQ"] = boot(V["F4"][gq4], P[c]["F4"][gq4], P["B3_h56"]["F4"][gq4], ALPHA, NB)
        for k in ["CSR", *qz]:
            row[f"{k}_all"] = boot(V[k], P[c][k], P["B3_h56"][k], ALPHA, NB)
            lm = late(k)
            row[f"{k}_late"] = boot(V[k][lm], P[c][k][lm], P["B3_h56"][k][lm], ALPHA, NB)
        row["CSQZ_pool"] = boot(*pooled(qz, c, "B3_h56"), ALPHA, NB)
        row["CSQB_pool"] = boot(*pooled(qb, c, "B3_h56"), ALPHA, NB)
        for sname in ("F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F2_709", "F4_709"):
            f, m = S[sname]
            row[sname] = boot(V[f.name][m], P[c][f.name][m], P["B3_h56"][f.name][m], ALPHA, NB)
        BM[f"{c} − B3_h56"] = row
    BM["H17b − H17a"] = {"F4_GQ": boot(V["F4"][gq4], P["H17b"]["F4"][gq4], P["H17a"]["F4"][gq4], ALPHA, NB)}

    # extra descriptive scores
    for n in P:
        for k in ["CSR", *qz]:
            lm = late(k)
            v = V[k]
            R[n][f"{k}_all"] = weighted_rmse(v.occupancy.to_numpy(), P[n][k], v.n_segments.to_numpy())
            R[n][f"{k}_late"] = weighted_rmse(v.occupancy.to_numpy()[lm], P[n][k][lm], v.n_segments.to_numpy()[lm])
        dw = V["F4"].trip_date.dt.day_of_week.to_numpy()
        R[n]["F4_GQ_bias_wkday"] = wbias(V["F4"], P[n]["F4"], gq4 & (dw < 5))
        R[n]["F4_GQ_bias_sat"] = wbias(V["F4"], P[n]["F4"], gq4 & (dw == 5))
        R[n]["F4_GQ_bias_sun"] = wbias(V["F4"], P[n]["F4"], gq4 & (dw == 6))

    # test exposure (no labels)
    test = load("test").reset_index(drop=True)
    T = {n: np.clip(b3_level_profile(df, test, TEST_CUT, c), 0, None) for n, c in CONFIGS.items()}
    w = 1 / test.n_segments.to_numpy()
    g = test.train_n.isin(GQ).to_numpy()
    wk = np.where(test.trip_date.dt.day_of_week >= 5, "weekend", "weekday")
    win = np.where(test.trip_date < PUB_END, "pub", "priv")
    ex = pd.DataFrame({"win": win, "day": wk} | T)[g]
    EXPO = ex.groupby(["win", "day"])[list(T)].mean().round(4)
    TX = {}
    for n in ("H17a", "H17b"):
        d = T[n] - T["B3_h56"]
        TX[n] = {"rms_diff_vs_B3": float(np.sqrt(np.average(d ** 2, weights=w))),
                 "pearson_vs_B3": float(np.corrcoef(T[n], T["B3_h56"])[0, 1]),
                 "trip_weight_share_changed": float(w[d != 0].sum() / w.sum()),
                 "non_27_28_identical": bool(np.array_equal(T[n][~g], T["B3_h56"][~g]))}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    wall = time.perf_counter() - t0

    tab = pd.DataFrame(R).T
    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F1_core", "F3_core", "F2_core", "F4_core",
            "F4_all", "F4_GQ", "F4_GQ_bias", "F4_GQ_bias_wkday", "F4_GQ_bias_sat", "F4_GQ_bias_sun",
            "CSR_all", "CSR_late", *[f"{k}_{s}" for k in qz for s in ("all", "late")], "CSQZ_pool", "CSQB_pool",
            "F1_709", "F2_709", "F4_709"]
    cols = [c for c in cols if c in tab.columns]
    L = ["", "## 2. Results (calendar v2)", "",
         f"`scripts/run_phase3_h17.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, {dt.datetime.now():%Y-%m-%d %H:%M}. "
         f"Wall {wall:.0f} s, peak RSS {peak:.0f} MB, {os.cpu_count()} CPUs.",
         f"B3_h56 here equals the champion: **{same_champ}**. Deterministic in-process rerun identical: **{det}**. "
         "Non-gated rows bit-identical to B3 on every fold (asserted; the run aborts otherwise): **True**.", "",
         "### Gate membership per fold (all gated trains; scored ∩ gated)", "",
         pd.DataFrame({"gated": {k: GATE[k] for k in GATE}, "scored∩gated": scored_gated | {"test": GATE["test"]}}).to_markdown(), "",
         "### Fold bit-identity to B3 (whole fold)", "", pd.DataFrame(ident).to_markdown(), "",
         "### Scores (official WRMSE; bias = mean(pred − actual), 1/n_segments weights)", "", tab[cols].T.round(4).to_markdown(), "",
         "### Paired trip bootstrap, 97.5% CI of WRMSE(candidate) − WRMSE(ref), 2000 resamples, seed 0 (✓ CI < 0, ✗ CI > 0)", "",
         pd.DataFrame(BM).to_markdown(), "",
         "### Test exposure (no labels; fit on all history < 2026-03-01): 27/28 mean prediction", "", EXPO.to_markdown(), "",
         pd.DataFrame(TX).round(5).to_markdown(), ""]
    with open(ROOT / "reports" / "phase3_h17.md", "a") as fh:
        fh.write("\n".join(L) + "\n")

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 63, len(old)
    rows = [{"exp_id": f"E{64 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "H17", "git_sha": sha + ("+dirty" if dirty else ""), "model": "B3",
             "config": json.dumps(CONFIGS[n] | {"calendar": "v2"}), "protocol_version": "v3", "seed": 0,
             "runtime_s": round(wall, 1), "peak_rss_mb": round(peak), "decision": "", "notes": "reports/phase3_h17.md; slot-2 bar"}
            | {k: round(v, 5) for k, v in R[n].items() if k in old.columns}
            for i, n in enumerate(("H17a", "H17b"))]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(tab[cols].T.round(4).to_string())
    print(json.dumps(BM, ensure_ascii=False, indent=0))
    print(json.dumps(TX, indent=0))
    print(EXPO.to_string())
    print(f"gate={GATE}\nsame_champ={same_champ} det={det} wall={wall:.0f}s peak={peak:.0f}MB")


if __name__ == "__main__":
    main()
