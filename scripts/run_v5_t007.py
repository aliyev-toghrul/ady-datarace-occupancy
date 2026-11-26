"""TASK-007 runner (reports/v5_t007.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v5_t007.py
"""

from __future__ import annotations

import datetime as dt
import faulthandler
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
from ady.metric import weighted_rmse  # noqa: E402
from ady.ml_v5 import CONFIGS, FEATURES, features, fit_all, old_enough, predict  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB = 0.01, 2000
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
WARM = ("F1", "F3", "F2")
FAMILIES = ("A1", "A2", "A3", "A5")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def tick(msg, t0=time.perf_counter()):
    """Progress to stderr (stage names and timings only, never scores)."""
    print(f"[{time.perf_counter() - t0:6.1f}s rss {rss_mb():.0f} MB] {msg}", file=sys.stderr, flush=True)


def run_all(df, test):
    """Fit once per (fold, family) and predict all five configs. Returns preds, fit info, seconds per family."""
    cache, preds, fits, wall = {}, {n: {} for n in CONFIGS}, {}, dict.fromkeys(FAMILIES, 0.0)
    scen = [(f.name, *split(df, f), f) for f in p2.ALL_FOLDS] + [("test", df, test, None)]
    for key, hist, rows, f in scen:
        cut = TEST_CUT if f is None else f.cutoff
        tick(f"scenario {key}")
        built = features(hist, rows, cut)
        if not built[1].any():
            for n in CONFIGS:
                preds[n][key] = np.clip(built[0].base.to_numpy(), 0, None)
            continue
        assert f is None or f.truncate_route is None, key
        models = {}
        for fam in FAMILIES:
            t0 = time.perf_counter()
            m = fit_all(df, cut, cache, only=(fam,))
            models[fam], models["info"] = m[fam], m["info"]
            wall[fam] += time.perf_counter() - t0
            tick(f"fit {key} {fam}")
            assert wall[fam] < 720 and rss_mb() < 1024, ("abort rule", fam, wall[fam], rss_mb())
        for n in CONFIGS:
            p = predict(models, n, hist, rows, cut, built=built)
            assert len(p) == len(rows) and np.isfinite(p).all()
            preds[n][key] = np.clip(p, 0, None)
        fits[key] = models
    return preds, fits, wall


def peak_bias(v, p, warm):
    tm = v.groupby("trip_id").occupancy.transform("mean").to_numpy()
    m = warm & (tm > 0.85)
    n_trips = int(v.trip_id[m].nunique())
    if not n_trips:  # F3 has no warm peak trip
        return float("nan"), 0
    return float(np.average(p[m] - v.occupancy.to_numpy()[m], weights=1 / v.n_segments.to_numpy()[m])), n_trips


def main():
    faulthandler.dump_traceback_later(150, repeat=True)
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    V, Hh = {}, {}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)
    G = {k: old_enough(Hh[k], V[k], next(f.cutoff for f in p2.ALL_FOLDS if f.name == k)) for k in V}
    V["test"], G["test"] = test, old_enough(df, test, TEST_CUT)
    gated = {k: sorted(int(x) for x in V[k].train_n[G[k]].unique()) for k in V}
    assert gated["test"] == [709, 710, 731, 732, 733, 734], gated["test"]

    folds_only = [f.name for f in p2.ALL_FOLDS]
    base_cfg = lambda cfg: {f.name: np.clip(b3_level_profile(Hh[f.name], V[f.name], f.cutoff, cfg), 0, None)
                            for f in p2.ALL_FOLDS} | {"test": np.clip(b3_level_profile(df, test, TEST_CUT, cfg), 0, None)}
    P = {"B3_h56": base_cfg({"half_life": 56}), "H17b": base_cfg(H17B)}
    dry = "--dry" in sys.argv  # scoring-code check: H17b stands in for every config; nothing is written
    if dry:
        new, FIT, WALL = {n: P["H17b"] for n in CONFIGS}, {}, dict.fromkeys(FAMILIES, 0.0)
    else:
        new, FIT, WALL = run_all(df, test)  # all configs finish before anything is scored
    P |= new
    tick("refit")
    again = new if dry else run_all(df, test)[0]
    if not dry:  # keep predictions on disk (gitignored logs/) so a later reporting bug needs no refit
        np.savez(ROOT / "logs" / "v5_t007_preds.npz", **{f"{n}|{k}": a for n in CONFIGS for k, a in P[n].items()})
    tick("scoring")
    diff = {n: float(max(np.max(np.abs(again[n][k] - P[n][k])) for k in V)) for n in CONFIGS}
    for n in CONFIGS:
        for k in V:
            assert np.array_equal(P[n][k][~G[k]], P["H17b"][k][~G[k]]), f"non-gated differs {n} {k}"

    warm_mask = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    R = {}
    for n in P:
        preds = {k: P[n][k] for k in folds_only}
        r = p2.summarize(df, preds) | e1.extra_scores(df, preds)
        for f in FOLDS:
            v, p, warm = V[f.name], P[n][f.name], warm_mask[f.name]
            late = ((v.trip_date - pd.Timestamp(f.cutoff)).dt.days >= EARLY_DAYS).to_numpy()
            if f.name == "F2":
                r["F2_warm_late"] = weighted_rmse(v.occupancy[warm & late], p[warm & late], v.n_segments[warm & late])
            if f.name in WARM:
                r[f"{f.name}_peak_bias"], r[f"{f.name}_peak_trips"] = peak_bias(v, p, warm)
        for k in ("CSR",):
            r[f"{k}_all"] = weighted_rmse(V[k].occupancy, P[n][k], V[k].n_segments)
        R[n] = r

    qb = [f.name for f in CS_FOLDS if "QB" in f.name]
    qb_val = pd.concat([V[k].assign(trip_id=k + "_" + V[k].trip_id.astype(str)) for k in qb])

    def ci(n, k):
        if k == "F4_all":
            return boot(V["F4"], P[n]["F4"], P["H17b"]["F4"], ALPHA, NB)
        if k == "CSQB_pool":
            return boot(qb_val, np.concatenate([P[n][x] for x in qb]),
                        np.concatenate([P["H17b"][x] for x in qb]), ALPHA, NB)
        f, kind = k.split("_")
        m = warm_mask[f] if kind == "warm" else (
            (V[f].trip_date - pd.Timestamp(next(x.cutoff for x in FOLDS if x.name == f))).dt.days < EARLY_DAYS).to_numpy()
        return boot(V[f][m], P[n][f][m], P["H17b"][f][m], ALPHA, NB)

    tick("bootstrap")
    keys = [f"{f}_warm" for f in WARM] + ["F1_early", "F4_all", "CSQB_pool"]
    BM = {n: {k: ci(n, k) for k in keys} for n in CONFIGS}

    w = 1 / test.n_segments.to_numpy()
    tx = {n: {"rms_diff_vs_H17b": float(np.sqrt(np.average((P[n]["test"] - P["H17b"]["test"]) ** 2, weights=w))),
              "pearson_vs_H17b": float(np.corrcoef(P[n]["test"], P["H17b"]["test"])[0, 1])} for n in CONFIGS}
    base, verdict, qual = R["H17b"], {}, []
    for n in CONFIGS:
        r, b = R[n], BM[n]
        gain = base["mean3_warm"] - r["mean3_warm"]
        better = sum(b[f"{k}_warm"].endswith("✓") for k in WARM)
        worse = sum(b[f"{k}_warm"].endswith("✗") for k in WARM)
        ok = diff[n] <= 1e-9
        promote = (ok and r["mean3_warm"] <= 0.1013 and better >= 2 and worse == 0
                   and not b["F4_all"].endswith("✗") and not b["CSQB_pool"].endswith("✗"))
        slot2 = (ok and worse == 0 and (gain >= 0.001 or b["F1_early"].endswith("✓"))
                 and tx[n]["rms_diff_vs_H17b"] >= 0.005)
        v = "PROMOTE" if promote else ("SLOT2" if slot2 else "REJECT")
        verdict[n] = {"gain_mean3_warm": round(gain, 5), "warm CIs below 0": better, "warm CIs above 0": worse,
                      "F1_early CI below 0": b["F1_early"].endswith("✓"), "F4_all not worse": not b["F4_all"].endswith("✗"),
                      "CSQB not worse": not b["CSQB_pool"].endswith("✗"),
                      "rms>=.005": tx[n]["rms_diff_vs_H17b"] >= 0.005, "refit<=1e-9": ok, "verdict": v}
        if v != "REJECT":
            qual.append(n)
    best = min(qual, key=lambda n: R[n]["mean3_warm"]) if qual else None
    if best and "A4" in qual and R["A4"]["mean3_warm"] - R[best]["mean3_warm"] <= 0.0005:
        best = "A4"

    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_warm_late",
            "F1_core", "F3_core", "F2_core", "F4_core", "F1_709", "F2_709", "F4_709", "F4_all", "F4_GQ", "CSR_all",
            "CSQZ_pool", "CSQB_pool", "F1_peak_bias", "F3_peak_bias", "F2_peak_bias",
            "F1_peak_trips", "F3_peak_trips", "F2_peak_trips"]
    scores = pd.DataFrame(R).loc[cols, ["B3_h56", "H17b", *CONFIGS]].astype(float).round(4)
    its, info = {}, {}
    for k, m in FIT.items():
        info[k] = m["info"] | {"gated_trains": str(gated[k])}
        for fam in ("A1", "A2", "A5"):
            its.setdefault(f"{fam} best_iter (seeds 0,1,2)", {})[k] = ", ".join(map(str, m[fam].best_iter))
        its.setdefault("A3 coefficients", {})[k] = m["A3"].n_coef
    win = np.where(test.trip_date < PUB_END, "public", "private")
    grp = np.select([test.train_n.isin((27, 28)), test.train_n.isin((709, 710))], ["27/28", "709/710"], "731-734")
    expo = pd.DataFrame({"group": grp, "window": win} | {n: P[n]["test"] for n in ["H17b", *CONFIGS]}).groupby(
        ["group", "window"]).mean().round(4)
    total, peak = time.perf_counter() - t0, rss_mb()
    assert peak < 1024

    if dry:
        print(f"dry run ok: {len(scores)} score rows, {len(verdict)} verdicts, peak RSS {peak:.0f} MB")
        return
    sections = [
        ("Scores (official WRMSE; peak_bias = pred - actual on warm peak trips)", scores),
        ("Paired trip bootstrap 99% CI, WRMSE(model) - WRMSE(H17b); check = below 0, cross = above", pd.DataFrame(BM)),
        ("Verdict checks", pd.DataFrame(verdict)),
        ("Training sets", pd.DataFrame(info).T),
        ("Tree counts / coefficients", pd.DataFrame(its)),
        ("Test mean prediction by group and window (no labels)", expo),
        ("Test exposure", pd.DataFrame(tx).round(5)),
    ]
    head = (f"`scripts/run_v5_t007.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s including an in-process refit "
            f"(first run per family: {', '.join(f'{k} {v:.0f} s' for k, v in WALL.items())}), peak RSS {peak:.0f} MB. "
            f"Max |refit - first run|: {diff}. Non-gated rows equal H17b bit-for-bit (asserted). "
            f"Best qualifier by the fixed rule: {best}. Second-process rerun left to the CDO.")
    with open(ROOT / "reports" / "v5_t007.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 69, len(old)
    famsec = WALL | {"A4": sum(WALL[k] for k in ("A1", "A2", "A3"))}
    rows = [{"exp_id": f"E{70 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T007", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"recency-ml-{n}",
             "config": json.dumps({"config": n, "base": H17B, "gate_days": 120, "half_life": 90,
                                   "n_features": len(FEATURES), "calendar": "v2"}),
             "protocol_version": "v3", "seed": "0,1,2", "runtime_s": round(famsec[n], 1), "peak_rss_mb": round(peak),
             "decision": verdict[n]["verdict"] + " (builder rule output; pending CDO eval)", "notes": "reports/v5_t007.md"}
            | {k: round(float(v), 5) for k, v in R[n].items() if k in old.columns} for i, n in enumerate(CONFIGS)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
