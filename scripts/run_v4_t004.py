"""TASK-004 runner (reports/v4_t004.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v4_t004.py
Appends §2 to reports/v4_t004.md and ledger rows E066/E067.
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
from run_phase3_exp2 import boot  # noqa: E402

from ady.baselines import b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.features_v2 import H17B  # noqa: E402
from ady.ml_v2 import FLOOR, StackedGBMv2, gated_trains  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
H = {"half_life": 56}
MODELS = {"V2a": "resid", "V2b": "xent"}
ALPHA, NB = 0.025, 2000
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
WARM = ("F1", "F3", "F2")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def fit_predict(df, test, kind, cache):
    """Predictions for every fold and for test, plus the fitted models."""
    preds, fitted = {}, {}
    t0 = time.perf_counter()
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        if gated_trains(hist, val, f.cutoff):
            assert f.truncate_route is None, f.name
            m = StackedGBMv2(kind, cache).fit(df, f.cutoff)
            p = m.predict(hist, val, f.cutoff)
            fitted[f.name] = m
        else:
            p = b3_level_profile(hist, val, f.cutoff, H17B)
        assert len(p) == len(val) and np.isfinite(p).all()
        preds[f.name] = np.clip(p, 0, None)
        assert time.perf_counter() - t0 < 600 and rss_mb() < 1024, "abort rule"
    m = StackedGBMv2(kind, cache).fit(df, TEST_CUT)
    preds["test"] = np.clip(m.predict(df, test, TEST_CUT), 0, None)
    fitted["test"] = m
    wall = time.perf_counter() - t0
    assert wall < 600 and rss_mb() < 1024, "abort rule"
    return preds, fitted, wall


def main() -> None:
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    V, Hh, GATE = {}, {}, {}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)
        GATE[f.name] = gated_trains(Hh[f.name], V[f.name], f.cutoff)
    GATE["test"] = gated_trains(df, test, TEST_CUT)
    assert GATE["test"] == [709, 710, 731, 732, 733, 734], GATE

    P = {n: {f.name: np.clip(b3_level_profile(Hh[f.name], V[f.name], f.cutoff, c), 0, None) for f in p2.ALL_FOLDS}
         | {"test": np.clip(b3_level_profile(df, test, TEST_CUT, c), 0, None)}
         for n, c in (("B3_h56", H), ("H17b", H17B))}

    cache, FIT, WALL = {}, {}, {}
    for n, kind in MODELS.items():  # both configs run before anything is printed
        P[n], FIT[n], WALL[n] = fit_predict(df, test, kind, cache)
    rerun_diff = {}
    fresh = {}
    for n, kind in MODELS.items():  # refit from an empty cache
        again, _, _ = fit_predict(df, test, kind, fresh)
        rerun_diff[n] = float(max(np.max(np.abs(again[k] - P[n][k])) for k in again))
    assert all(v <= 1e-9 for v in rerun_diff.values()), rerun_diff

    for n in MODELS:
        for k, v in [*V.items(), ("test", test)]:
            g = v.train_n.isin(GATE[k]).to_numpy()
            assert np.array_equal(P[n][k][~g], P["H17b"][k][~g]), f"non-gated differs {n} {k}"

    R = {}
    for n in P:
        folds = {k: P[n][k] for k in V}
        r = p2.summarize(df, folds) | e1.extra_scores(df, folds)
        for f in FOLDS:
            v, p = V[f.name], P[n][f.name]
            y, ns = v.occupancy.to_numpy(), v.n_segments.to_numpy()
            late = ((v.trip_date - pd.Timestamp(f.cutoff)).dt.days >= EARLY_DAYS).to_numpy()
            warm = v.train_n.isin(set(Hh[f.name].train_n)).to_numpy()
            end = (v.train_n.isin(CORE_TRAINS) & ((v.segment_order == 1) | (v.segment_order == v.n_segments))).to_numpy()
            peak = y > 0.85
            if f.name == "F2":
                r["F2_warm_late"] = weighted_rmse(y[warm & late], p[warm & late], ns[warm & late])
            r[f"{f.name}_peak_bias"] = float(np.average(p[peak] - y[peak], weights=1 / ns[peak])) if peak.any() else np.nan
            r[f"{f.name}_core_endpoint"] = weighted_rmse(y[end], p[end], ns[end])
        for k in ["CSR", *[f.name for f in CS_FOLDS if "QZ" in f.name]]:
            v = V[k]
            r[f"{k}_all"] = weighted_rmse(v.occupancy.to_numpy(), P[n][k], v.n_segments.to_numpy())
        R[n] = r

    qb = [f.name for f in CS_FOLDS if "QB" in f.name]

    def ci(n, ref, k, alpha=ALPHA):
        if k == "CSQB_pool":
            return boot(pd.concat([V[x] for x in qb]), np.concatenate([P[n][x] for x in qb]),
                        np.concatenate([P[ref][x] for x in qb]), alpha, NB)
        v = V[k.removesuffix("_warm")]
        m = v.train_n.isin(set(Hh[k.removesuffix("_warm")].train_n)).to_numpy() if k.endswith("_warm") else np.ones(len(v), bool)
        fk = k.removesuffix("_warm")
        return boot(v[m], P[n][fk][m], P[ref][fk][m], alpha, NB)

    keys = ["F1_warm", "F3_warm", "F2_warm", "F4", "CSQB_pool"]
    BM = {f"{n} - H17b (97.5%)": {k: ci(n, "H17b", k) for k in keys} for n in MODELS}
    B95 = {n: ci(n, "B3_h56", "F2_warm", 0.05) for n in ("H17b", *MODELS)}

    base, verdict = R["H17b"], {}
    for n in MODELS:
        r, b = R[n], BM[f"{n} - H17b (97.5%)"]
        gain = base["mean3_warm"] - r["mean3_warm"]
        better = sum(b[f"{k}_warm"].endswith("✓") for k in WARM)
        worse = sum(b[f"{k}_warm"].endswith("✗") for k in WARM)
        checks = {
            "mean3_warm<=0.1003": r["mean3_warm"] <= 0.1003,
            "warm CIs: >=2 below 0, none above": better >= 2 and worse == 0,
            "F1_early better": r["F1_early"] < base["F1_early"],
            ">=2 late better": sum(r[k] < base[k] for k in ("F1_late", "F3_late", "F2_warm_late")) >= 2,
            "F4_all not worse": not b["F4"].endswith("✗"),
            "CSQB not worse": not b["CSQB_pool"].endswith("✗"),
            "in-process refit <=1e-9": rerun_diff[n] <= 1e-9,
        }
        out = "PROMOTE_CANDIDATE" if all(checks.values()) else (
            "SLOT2_CANDIDATE" if gain >= 0.0015 and worse == 0 else "REJECT")
        verdict[n] = {"gain_mean3_warm": round(gain, 5), **checks, "verdict": out}

    tab = pd.DataFrame(R)
    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_warm_late",
            "F1_core", "F3_core", "F2_core", "F4_core", "F1_core_endpoint", "F3_core_endpoint", "F2_core_endpoint",
            "F4_core_endpoint", "F1_709", "F2_709", "F4_709", "F4_all", "F4_GQ", "CSR_all",
            *[f"{f.name}_all" for f in CS_FOLDS if "QZ" in f.name], "CSQZ_pool", "CSQB_pool",
            "F1_peak_bias", "F3_peak_bias", "F2_peak_bias", "F4_peak_bias"]
    scores = tab.loc[cols, ["B3_h56", "H17b", "V2a", "V2b"]].astype(float).round(4)

    its = pd.DataFrame({n: {k: f"{m.best_iter} (raw {getattr(m, 'raw_best_iter', '-')}"
                            f"{', FLOOR' if getattr(m, 'raw_best_iter', 999) <= FLOOR else ''}), n={m.n_train}"
                            for k, m in FIT[n].items()} for n in MODELS})
    mod = FIT["V2a"]["F2"]
    gain = pd.Series(mod.model.feature_importance("gain"), index=mod.cols)
    imp = (gain / gain.sum()).sort_values(ascending=False).head(15).round(4).rename("gain_share").to_frame()
    gt1 = {k: m.n_label_gt1 for k, m in FIT["V2b"].items()}

    w = 1 / test.n_segments.to_numpy()
    grp = np.select([test.train_n.isin((27, 28)), test.train_n.isin((709, 710))], ["27/28", "709/710"], "731-734")
    win = np.where(test.trip_date < PUB_END, "public", "private")
    expo = pd.DataFrame({"group": grp, "window": win} | {n: P[n]["test"] for n in P}).groupby(["group", "window"]).mean().round(4)
    tx = {n: {"rms_diff_vs_H17b": float(np.sqrt(np.average((P[n]["test"] - P["H17b"]["test"]) ** 2, weights=w))),
              "pearson_vs_H17b": float(np.corrcoef(P[n]["test"], P["H17b"]["test"])[0, 1]),
              "pearson_vs_B3": float(np.corrcoef(P[n]["test"], P["B3_h56"]["test"])[0, 1])} for n in MODELS}
    wall, peak = time.perf_counter() - t0, rss_mb()
    assert peak < 1024

    gates = pd.DataFrame({"gated scored trains": {k: str(v) for k, v in GATE.items()}})
    sections = [
        ("Gate membership", gates),
        ("Scores (official WRMSE; peak bias = mean(pred-actual) on y>0.85)", scores),
        ("Paired trip bootstrap, WRMSE(model) - WRMSE(H17b); check mark = CI below 0, cross = above", pd.DataFrame(BM)),
        ("F2_warm 95% CI vs B3_h56", pd.Series(B95, name="F2_warm - B3_h56").to_frame()),
        ("Verdict checks", pd.DataFrame(verdict)),
        ("LightGBM iterations (floor = 20)", its),
        ("V2a F2 model: top-15 gain shares", imp),
        ("V2b training labels > 1 (clipped for training only)", pd.Series(gt1, name="rows").to_frame()),
        ("Test mean prediction by group and window (no labels)", expo),
        ("Test exposure", pd.DataFrame(tx).round(5)),
    ]
    head = (f"`scripts/run_v4_t004.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {wall:.0f} s (V2a {WALL['V2a']:.0f} s incl. feature build, "
            f"V2b {WALL['V2b']:.0f} s), peak RSS {peak:.0f} MB. Max |refit - first run|: {rerun_diff}. "
            "Non-gated rows equal H17b bit-for-bit on every fold and test (asserted). "
            "A clean second-process rerun is left to the CDO audit.")
    with open(ROOT / "reports" / "v4_t004.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))

    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 65, len(old)
    rows = [{"exp_id": f"E{66 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T004", "git_sha": sha + ("+dirty" if dirty else ""), "model": "LightGBM-stacked-v2",
             "config": json.dumps({"kind": MODELS[n], "base": H17B, "gate_days": 120, "calendar": "v2"}),
             "protocol_version": "v3", "seed": 0, "runtime_s": round(WALL[n], 1), "peak_rss_mb": round(peak),
             "decision": verdict[n]["verdict"] + " (builder rule output; pending CDO eval)", "notes": "reports/v4_t004.md"}
            | {k: round(float(v), 5) for k, v in R[n].items() if k in old.columns}
            for i, n in enumerate(MODELS)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
