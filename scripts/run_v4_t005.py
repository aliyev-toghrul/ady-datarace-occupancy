"""TASK-005 runner (reports/v4_t005.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v4_t005.py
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

from ady.baselines import _CAL, b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.features_v2 import H17B  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.profile_v2 import ProfileModel, gate  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
MODELS = {"P5a": "lgb", "P5b": "ridge"}
ALPHA, NB = 0.025, 2000
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
WARM = ("F1", "F3", "F2")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def fit_predict(df, test, kind, cache):
    preds, fitted, t0 = {}, {}, time.perf_counter()
    for f in p2.ALL_FOLDS:
        hist, val = split(df, f)
        if gate(hist, val, f.cutoff).any():
            assert f.truncate_route is None, f.name
            m = fitted[f.name] = ProfileModel(kind, cache).fit(df, f.cutoff)
            p = m.predict(hist, val, f.cutoff)
        else:
            p = b3_level_profile(hist, val, f.cutoff, H17B)
        assert len(p) == len(val) and np.isfinite(p).all()
        preds[f.name] = np.clip(p, 0, None)
        assert time.perf_counter() - t0 < 600 and rss_mb() < 1024, "abort rule"
    m = fitted["test"] = ProfileModel(kind, cache).fit(df, TEST_CUT)
    preds["test"] = np.clip(m.predict(df, test, TEST_CUT), 0, None)
    return preds, fitted, time.perf_counter() - t0


def within_share(v, p, mask):
    """Share of weighted squared error that is within-trip (deviation from the trip's mean error)."""
    d = pd.DataFrame({"t": v.trip_id.to_numpy()[mask], "e": (v.occupancy.to_numpy() - p)[mask],
                      "w": 1 / v.n_segments.to_numpy()[mask]})
    dev = d.e - d.groupby("t").e.transform("mean")
    return float(np.sum(d.w * dev ** 2) / np.sum(d.w * d.e ** 2))


def main():
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    V, Hh, G = {}, {}, {}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)
        G[f.name] = gate(Hh[f.name], V[f.name], f.cutoff)
    V["test"], G["test"] = test, gate(df, test, TEST_CUT)
    gated = {k: sorted(int(x) for x in V[k].train_n[G[k]].unique()) for k in V}
    assert gated["test"] == [731, 732, 733, 734], gated["test"]
    folds_only = [f.name for f in p2.ALL_FOLDS]

    P = {"H17b": {f.name: np.clip(b3_level_profile(Hh[f.name], V[f.name], f.cutoff, H17B), 0, None) for f in p2.ALL_FOLDS}
         | {"test": np.clip(b3_level_profile(df, test, TEST_CUT, H17B), 0, None)}}
    cache, FIT, WALL = {}, {}, {}
    for n, kind in MODELS.items():  # both configs run before anything is printed
        P[n], FIT[n], WALL[n] = fit_predict(df, test, kind, cache)
    fresh, diff = {}, {}
    for n, kind in MODELS.items():
        again = fit_predict(df, test, kind, fresh)[0]
        diff[n] = float(max(np.max(np.abs(again[k] - P[n][k])) for k in again))
        assert diff[n] <= 1e-9, diff
        for k in V:
            assert np.array_equal(P[n][k][~G[k]], P["H17b"][k][~G[k]]), f"non-gated differs {n} {k}"

    core = {f.name: V[f.name].train_n.isin(CORE_TRAINS).to_numpy() for f in FOLDS}
    R = {}
    for n in P:
        preds = {k: P[n][k] for k in folds_only}
        r = p2.summarize(df, preds) | e1.extra_scores(df, preds)
        for f in FOLDS:
            v, p = V[f.name], P[n][f.name]
            y, ns = v.occupancy.to_numpy(), v.n_segments.to_numpy()
            late = ((v.trip_date - pd.Timestamp(f.cutoff)).dt.days >= EARLY_DAYS).to_numpy()
            warm = v.train_n.isin(set(Hh[f.name].train_n)).to_numpy()
            end = core[f.name] & ((v.segment_order == 1) | (v.segment_order == v.n_segments)).to_numpy()
            if f.name == "F2":
                r["F2_warm_late"] = weighted_rmse(y[warm & late], p[warm & late], ns[warm & late])
            r[f"{f.name}_core_endpoint"] = weighted_rmse(y[end], p[end], ns[end])
            r[f"{f.name}_core_within_share"] = within_share(v, p, core[f.name])
        pool = pd.concat([V[f.name][core[f.name]] for f in FOLDS])  # F4 dates overlap F2 (pooled as specified)
        pp = np.concatenate([P[n][f.name][core[f.name]] for f in FOLDS])
        daytype = _CAL.daytype.reindex(pool.trip_date).to_numpy()
        for d in ("long_first", "long_mid", "post_long"):
            m = daytype == d
            r[f"core_{d}"] = weighted_rmse(pool.occupancy.to_numpy()[m], pp[m], pool.n_segments.to_numpy()[m])
        e = pool.occupancy.to_numpy() - pp
        key = np.concatenate([np.char.add(f.name, V[f.name].trip_id.to_numpy()[core[f.name]].astype(str)) for f in FOLDS])
        d = pd.DataFrame({"t": key, "e": e, "w": 1 / pool.n_segments.to_numpy()})
        r["pooled_core_within_share"] = float(np.sum(d.w * (d.e - d.groupby("t").e.transform("mean")) ** 2) / np.sum(d.w * d.e ** 2))
        for k in ["CSR", *[f.name for f in CS_FOLDS if "QZ" in f.name]]:
            r[f"{k}_all"] = weighted_rmse(V[k].occupancy.to_numpy(), P[n][k], V[k].n_segments.to_numpy())
        R[n] = r

    def ci(n, k):
        if k == "F4_all":
            return boot(V["F4"], P[n]["F4"], P["H17b"]["F4"], ALPHA, NB)
        f, kind = k.split("_")
        m = core[f] if kind == "core" else V[f].train_n.isin(set(Hh[f].train_n)).to_numpy()
        return boot(V[f][m], P[n][f][m], P["H17b"][f][m], ALPHA, NB)

    keys = [f"{f}_warm" for f in WARM] + [f"{f}_core" for f in (*WARM, "F4")] + ["F4_all"]
    BM = {n: {k: ci(n, k) for k in keys} for n in MODELS}
    base, verdict = R["H17b"], {}
    for n in MODELS:
        r, b = R[n], BM[n]
        gain = base["mean3_warm"] - r["mean3_warm"]
        better = sum(b[f"{k}_warm"].endswith("✓") for k in WARM)
        worse = sum(b[f"{k}_warm"].endswith("✗") for k in WARM)
        core_better = sum(b[f"{k}_core"].endswith("✓") for k in WARM)
        checks = {
            "mean3_warm<=0.1003": r["mean3_warm"] <= 0.1003,
            "warm CIs: >=2 below 0, none above": better >= 2 and worse == 0,
            "F1_early better": r["F1_early"] < base["F1_early"],
            ">=2 late better": sum(r[k] < base[k] for k in ("F1_late", "F3_late", "F2_warm_late")) >= 2,
            "F4_all not worse": not b["F4_all"].endswith("✗"),
            "gain>=0.0015": gain >= 0.0015,
            "core CI below 0 on >=2": core_better >= 2,
            "no warm CI above 0": worse == 0,
            "in-process refit <=1e-9": diff[n] <= 1e-9,
        }
        full = all(list(checks.values())[:5]) and diff[n] <= 1e-9
        slot2 = gain >= 0.0015 and core_better >= 2 and worse == 0
        verdict[n] = {"gain_mean3_warm": round(gain, 5), **checks,
                      "verdict": "PROMOTE_CANDIDATE" if full else ("SLOT2_CANDIDATE" if slot2 else "REJECT")}

    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_warm_late",
            "F1_core", "F3_core", "F2_core", "F4_core", "F1_core_endpoint", "F3_core_endpoint", "F2_core_endpoint",
            "F4_core_endpoint", "core_long_first", "core_long_mid", "core_post_long", "F1_core_within_share",
            "F3_core_within_share", "F2_core_within_share", "F4_core_within_share", "pooled_core_within_share",
            "F4_all", "CSR_all", "CSQZ_pool"]
    scores = pd.DataFrame(R).loc[cols, ["H17b", *MODELS]].astype(float).round(4)
    its = pd.DataFrame({"P5a best_iter": {k: f"{m.best_iter}{' (null model)' if m.best_iter < 5 else ''}"
                                          for k, m in FIT["P5a"].items()},
                        "train rows": {k: m.n_train for k, m in FIT["P5a"].items()},
                        "P5b coefficients": {k: m.n_coef for k, m in FIT["P5b"].items()}})
    w = 1 / test.n_segments.to_numpy()
    grp = np.select([test.train_n.isin((27, 28)), test.train_n.isin((709, 710))], ["27/28", "709/710"], "731-734")
    win = np.where(test.trip_date < PUB_END, "public", "private")
    expo = pd.DataFrame({"group": grp, "window": win} | {n: P[n]["test"] for n in P}).groupby(["group", "window"]).mean().round(4)
    tx = {n: {"rms_diff_vs_H17b": float(np.sqrt(np.average((P[n]["test"] - P["H17b"]["test"]) ** 2, weights=w))),
              "pearson_vs_H17b": float(np.corrcoef(P[n]["test"], P["H17b"]["test"])[0, 1])} for n in MODELS}
    m = G["test"] & (P["H17b"]["test"] > 0)
    ratio = pd.DataFrame({"train_n": test.train_n[m], "nonwork": _CAL.nonwork.reindex(test.trip_date[m]).to_numpy()}
                         | {n: P[n]["test"][m] / P["H17b"]["test"][m] for n in MODELS}).groupby(["train_n", "nonwork"]).mean().round(4)
    wall, peak = time.perf_counter() - t0, rss_mb()
    assert peak < 1024

    sections = [
        ("Gate membership (gated scored trains)", pd.DataFrame({"gated": {k: str(v) for k, v in gated.items()}})),
        ("Scores (official WRMSE; within_share = within-trip share of core SE)", scores),
        ("Paired trip bootstrap 97.5% CI, WRMSE(model) - WRMSE(H17b); check = below 0, cross = above", pd.DataFrame(BM)),
        ("Verdict checks", pd.DataFrame(verdict)),
        ("Fits", its),
        ("Test mean prediction by group and window (no labels)", expo),
        ("Test exposure", pd.DataFrame(tx).round(5)),
        ("Test mean prof_hat / b3_prof by train and nonwork", ratio),
    ]
    head = (f"`scripts/run_v4_t005.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {wall:.0f} s (P5a {WALL['P5a']:.0f} s, P5b {WALL['P5b']:.0f} s), "
            f"peak RSS {peak:.0f} MB. Max |refit - first run|: {diff}. Non-gated rows equal H17b bit-for-bit "
            "(asserted). core_long_*: core rows pooled over F1-F4. Second-process rerun left to the CDO.")
    with open(ROOT / "reports" / "v4_t005.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 67, len(old)
    rows = [{"exp_id": f"E{68 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T005", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"profile-{MODELS[n]}",
             "config": json.dumps({"kind": MODELS[n], "base": H17B, "gate_days": 120, "calendar": "v2"}),
             "protocol_version": "v3", "seed": 0, "runtime_s": round(WALL[n], 1), "peak_rss_mb": round(peak),
             "decision": verdict[n]["verdict"] + " (builder rule output; pending CDO eval)", "notes": "reports/v4_t005.md"}
            | {k: round(float(v), 5) for k, v in R[n].items() if k in old.columns} for i, n in enumerate(MODELS)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
