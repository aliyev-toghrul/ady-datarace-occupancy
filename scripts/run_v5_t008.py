"""TASK-008 runner (reports/v5_t008.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v5_t008.py [--dry]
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
from run_v4_t005 import rss_mb, within_share  # noqa: E402

from ady.baselines import _CAL, b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.data import load  # noqa: E402
from ady.features_v2 import H17B  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.profile_v2 import gate  # noqa: E402
from ady.profile_v5 import CONFIGS, FAMILIES, KEY, fit_family, parts, predict  # noqa: E402
from ady.validation import CORE_TRAINS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB = 0.01, 2000
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
WARM = ("F1", "F3", "F2")


def run_all(df, test):
    cache, preds, fits, falls, wall = {}, {n: {} for n in CONFIGS}, {}, {}, dict.fromkeys(FAMILIES, 0.0)
    scen = [(f.name, *split(df, f), f) for f in p2.ALL_FOLDS] + [("test", df, test, None)]
    for key, hist, rows, f in scen:
        cut = TEST_CUT if f is None else f.cutoff
        pt = parts(hist, rows, cut)
        falls[key] = {"gated rows": int(pt["gate"].sum()), "fallback rows": int((pt["gate"] & ~pt["use"]).sum())}
        if not pt["gate"].any():
            for n in CONFIGS:
                preds[n][key] = np.clip(pt["lvl"] * pt["prof"], 0, None)
            continue
        assert f is None or f.truncate_route is None, key
        models = {}
        for fam in FAMILIES:
            t0 = time.perf_counter()
            models[fam] = fit_family(df, fam, cut, cache)
            wall[fam] += time.perf_counter() - t0
            assert wall[fam] < 720 and rss_mb() < 1000, ("abort rule", fam, wall[fam], rss_mb())
        for n in CONFIGS:
            p = predict(models, n, pt)
            assert len(p) == len(rows) and np.isfinite(p).all()
            preds[n][key] = np.clip(p, 0, None)
        fits[key] = {"B1 best_iter (seeds 0,1,2)": ", ".join(map(str, models["B1"].best_iter)),
                     "train rows": models["B1"].n_train, "weight sum": round(models["B1"].weight_sum, 1)}
        print(f"fitted {key} (rss {rss_mb():.0f} MB)", file=sys.stderr, flush=True)
    return preds, fits, falls, wall


def main():
    dry = "--dry" in sys.argv  # scoring-code check: H17b stands in for every config; nothing is written
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    V, Hh = {}, {}
    for f in p2.ALL_FOLDS:
        Hh[f.name], V[f.name] = split(df, f)
    G = {f.name: gate(Hh[f.name], V[f.name], f.cutoff) for f in p2.ALL_FOLDS}
    V["test"], G["test"] = test, gate(df, test, TEST_CUT)
    assert sorted(test.train_n[G["test"]].unique()) == list(CORE_TRAINS)
    folds_only = [f.name for f in p2.ALL_FOLDS]
    P = {"H17b": {f.name: np.clip(b3_level_profile(Hh[f.name], V[f.name], f.cutoff, H17B), 0, None)
                  for f in p2.ALL_FOLDS} | {"test": np.clip(b3_level_profile(df, test, TEST_CUT, H17B), 0, None)}}
    if dry:
        new, FIT, FALL, WALL = {n: P["H17b"] for n in CONFIGS}, {}, {}, dict.fromkeys(FAMILIES, 0.0)
        diff = dict.fromkeys(CONFIGS, 0.0)
    else:
        new, FIT, FALL, WALL = run_all(df, test)  # all configs finish before anything is scored
        np.savez(ROOT / "logs" / "v5_t008_preds.npz", **{f"{n}|{k}": a for n in CONFIGS for k, a in new[n].items()})
        gc.collect()
        again = run_all(df, test)[0]
        diff = {n: float(max(np.max(np.abs(again[n][k] - new[n][k])) for k in V)) for n in CONFIGS}
    P |= new
    for n in CONFIGS:
        for k in V:
            assert np.array_equal(P[n][k][~G[k]], P["H17b"][k][~G[k]]), f"non-gated differs {n} {k}"

    core = {f.name: V[f.name].train_n.isin(CORE_TRAINS).to_numpy() for f in FOLDS}
    warm = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    days = {f.name: (V[f.name].trip_date - pd.Timestamp(f.cutoff)).dt.days.to_numpy() for f in FOLDS}
    R = {}
    for n in P:
        preds = {k: P[n][k] for k in folds_only}
        r = p2.summarize(df, preds) | e1.extra_scores(df, preds)
        for f in FOLDS:
            v, p = V[f.name], P[n][f.name]
            y, ns = v.occupancy.to_numpy(), v.n_segments.to_numpy()
            if f.name == "F2":
                m = warm["F2"] & (days["F2"] >= EARLY_DAYS)
                r["F2_warm_late"] = weighted_rmse(y[m], p[m], ns[m])
            end = core[f.name] & ((v.segment_order == 1) | (v.segment_order == v.n_segments)).to_numpy()
            r[f"{f.name}_core_endpoint"] = weighted_rmse(y[end], p[end], ns[end])
            r[f"{f.name}_core_within_share"] = within_share(v, p, core[f.name])
        R[n] = r

    def ci(n, k):
        if k == "F4_all":
            return boot(V["F4"], P[n]["F4"], P["H17b"]["F4"], ALPHA, NB)
        f, kind = k.split("_")
        m = {"warm": warm[f], "core": core[f], "early": days[f] < EARLY_DAYS}[kind]
        return boot(V[f][m], P[n][f][m], P["H17b"][f][m], ALPHA, NB)

    keys = [f"{f}_warm" for f in WARM] + ["F1_early"] + [f"{f}_core" for f in (*WARM, "F4")] + ["F4_all"]
    BM = {n: {k: ci(n, k) for k in keys} for n in CONFIGS}

    verdict, qual = {}, []
    for n in CONFIGS:
        r, b = R[n], BM[n]
        better = sum(b[f"{k}_warm"].endswith("✓") for k in WARM)
        worse = sum(b[f"{k}_warm"].endswith("✗") for k in WARM)
        cb = sum(b[f"{k}_core"].endswith("✓") for k in WARM)
        cw = sum(b[f"{k}_core"].endswith("✗") for k in WARM)
        ok = diff[n] <= 1e-9
        promote = ok and r["mean3_warm"] <= 0.1013 and better >= 2 and worse == 0 and not b["F4_all"].endswith("✗")
        slot2 = ok and worse == 0 and cb >= 2 and cw == 0 and r["mean3_warm"] <= 0.1033
        v = "PROMOTE" if promote else ("SLOT2" if slot2 else "REJECT")
        verdict[n] = {"gain_mean3_warm": round(R["H17b"]["mean3_warm"] - r["mean3_warm"], 5), "warm below 0": better,
                      "warm above 0": worse, "core below 0": cb, "core above 0": cw,
                      "mean3_warm<=.1033": r["mean3_warm"] <= 0.1033, "F4_all not worse": not b["F4_all"].endswith("✗"),
                      "refit<=1e-9": ok, "verdict": v}
        if v != "REJECT":
            qual.append(n)
    best = min(qual, key=lambda n: R[n]["mean3_warm"]) if qual else None
    if best and "B3" in qual and R["B3"]["mean3_warm"] - R[best]["mean3_warm"] <= 0.0005:
        best = "B3"

    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_warm_late",
            *[f"{f}_core" for f in (*WARM, "F4")], *[f"{f}_core_endpoint" for f in (*WARM, "F4")],
            *[f"{f}_core_within_share" for f in (*WARM, "F4")], "F4_all", "F4_GQ", "CSR_all", "CSQZ_pool", "CSQB_pool"]
    old = pd.read_csv(ROOT / "experiments" / "ledger.csv")
    ref = old.set_index("exp_id").loc["E068_P5a_calv2"]
    table = pd.DataFrame(R).loc[cols, ["H17b", *CONFIGS]].astype(float)
    table.insert(1, "P5a_ref(E068)", [float(ref[c]) if c in ref.index else np.nan for c in cols])
    table = table.round(4)
    w = 1 / test.n_segments.to_numpy()
    tx = {n: {"rms_diff_vs_H17b": float(np.sqrt(np.average((P[n]["test"] - P["H17b"]["test"]) ** 2, weights=w))),
              "pearson_vs_H17b": float(np.corrcoef(P[n]["test"], P["H17b"]["test"])[0, 1])} for n in CONFIGS}
    win = np.where(test.trip_date < PUB_END, "public", "private")
    grp = np.select([test.train_n.isin((27, 28)), test.train_n.isin((709, 710))], ["27/28", "709/710"], "731-734")
    expo = pd.DataFrame({"group": grp, "window": win} | {n: P[n]["test"] for n in ["H17b", *CONFIGS]}).groupby(
        ["group", "window"]).mean().round(4)
    m = G["test"] & (P["H17b"]["test"] > 0)
    keyf = {"train_n": test.train_n[m], "nonwork": _CAL.nonwork.reindex(test.trip_date[m]).to_numpy()}
    ratio = pd.DataFrame(keyf | {n: P[n]["test"][m] / P["H17b"]["test"][m] for n in CONFIGS}).groupby(
        ["train_n", "nonwork"]).mean().round(4)
    # level check on real test trips: trip mean of the prediction against the trip mean of H17b
    trip = [test.loc[G["test"], k] for k in KEY]
    h = pd.Series(P["H17b"]["test"][G["test"]]).groupby([t.to_numpy() for t in trip]).mean()
    lvlchk = {n: {"max |trip mean - H17b trip mean|": float(np.max(np.abs(
        pd.Series(P[n]["test"][G["test"]]).groupby([t.to_numpy() for t in trip]).mean() - h)))} for n in CONFIGS}
    total, peak = time.perf_counter() - t0, rss_mb()
    assert peak < 1000
    if dry:
        print(f"dry run ok: {len(table)} score rows, {len(verdict)} verdicts, peak RSS {peak:.0f} MB")
        return

    sections = [
        ("Scores (official WRMSE; within_share = within-trip share of core SE)", table),
        ("Paired trip bootstrap 99% CI, WRMSE(model) - WRMSE(H17b); check = below 0, cross = above", pd.DataFrame(BM)),
        ("Verdict checks", pd.DataFrame(verdict)),
        ("Fits", pd.DataFrame(FIT).T),
        ("Reference-set fallback counts", pd.DataFrame(FALL).T),
        ("Test mean prediction by group and window (no labels)", expo),
        ("Test exposure", pd.DataFrame(tx).round(5)),
        ("Test mean pred / H17b by train and nonwork", ratio),
        ("Test level check", pd.DataFrame(lvlchk)),
    ]
    head = (f"`scripts/run_v5_t008.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s including an in-process refit (first run: "
            f"{', '.join(f'{k} {v:.0f} s' for k, v in WALL.items())}), peak RSS {peak:.0f} MB. "
            f"Max |refit - first run|: {diff}. Non-gated rows equal H17b bit-for-bit (asserted). "
            f"Best qualifier by the fixed rule: {best}. Second-process rerun left to the CDO.")
    with open(ROOT / "reports" / "v5_t008.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    assert len(old) == 74, len(old)
    famsec = WALL | {"B3": sum(WALL.values())}
    rows = [{"exp_id": f"E{75 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T008", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"normprofile-{n}",
             "config": json.dumps({"config": n, "base": H17B, "gate_days": 120, "half_life": 90, "calendar": "v2"}),
             "protocol_version": "v3", "seed": "0,1,2", "runtime_s": round(famsec[n], 1), "peak_rss_mb": round(peak),
             "decision": verdict[n]["verdict"] + " (builder rule output; pending CDO eval)", "notes": "reports/v5_t008.md"}
            | {k: round(float(v), 5) for k, v in R[n].items() if k in old.columns} for i, n in enumerate(CONFIGS)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ROOT / "experiments" / "ledger.csv", index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
