"""TASK-010 runner (reports/v5_t010.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v5_t010.py [--dry | --rerun D1|D2]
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
from ady.combine_v5 import C2A, CANDIDATES, d1, d2, fit_core  # noqa: E402
from ady.data import load  # noqa: E402
from ady.features_v2 import H17B  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.profile_v2 import gate  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB = 0.01, 2000
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
WARM = ("F1", "F3", "F2")
PREDS = ROOT / "logs" / "v5_t010_preds.npz"


def scenarios(df, test):
    return [(f.name, *split(df, f), f.cutoff) for f in p2.ALL_FOLDS] + [("test", df, test, TEST_CUT)]


def run_candidates(df, test, names):
    cache, out = {}, {n: {} for n in names}
    for key, hist, rows, cut in scenarios(df, test):
        if "D1" in names:
            out["D1"][key] = d1(hist, rows, cut)
        if "D2" in names:
            out["D2"][key] = d2(fit_core(df, hist, rows, cut, cache), hist, rows, cut)
            print(f"D2 {key} (rss {rss_mb():.0f} MB)", file=sys.stderr, flush=True)
        assert rss_mb() < 1000
    return out


def rerun(name):
    df, test = load("train"), load("test").reset_index(drop=True)
    new = run_candidates(df, test, (name,))[name]
    z = np.load(PREDS)
    diff = float(max(np.max(np.abs(new[k] - z[f"{name}|{k}"])) for k in new))
    line = (f"\n## 3. Fresh-process rerun\n\n`--rerun {name}` ({dt.datetime.now():%H:%M}): max |difference| over "
            f"{len(new)} scenarios (all folds and test) = {diff}; peak RSS {rss_mb():.0f} MB.\n")
    assert diff <= 1e-9, line
    with open(ROOT / "reports" / "v5_t010.md", "a") as fh:
        fh.write(line)
    print(line)


def main():
    if "--rerun" in sys.argv:
        return rerun(sys.argv[sys.argv.index("--rerun") + 1])
    dry = "--dry" in sys.argv  # scoring-code check: H17b stands in for both candidates; nothing is written
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    cut = {k: c for k, _, _, c in scenarios(df, test)}
    V = {k: r for k, _, r, _ in scenarios(df, test)}
    Hh = {k: h for k, h, _, _ in scenarios(df, test)}
    base = lambda cfg: {k: np.clip(b3_level_profile(Hh[k], V[k], cut[k], cfg), 0, None) for k in V}
    P = {"B3_h56": base({"half_life": 56}), "H17b": base(H17B)}
    checks = {}
    if dry:
        P |= {n: P["H17b"] for n in CANDIDATES}
    else:
        P |= run_candidates(df, test, CANDIDATES)
        z8, z9 = np.load(ROOT / "logs" / "v5_t008_preds.npz"), np.load(ROOT / "logs" / "v5_t009_preds.npz")
        gm = {k: gate(Hh[k], V[k], cut[k]) for k in V}
        checks = {
            "D1 vs saved T009 C2a": float(max(np.max(np.abs(P["D1"][k] - z9[f"C2a|{k}"])) for k in V)),
            "D2 core rows vs saved T008 B1": float(max(np.max(np.abs(P["D2"][k][gm[k]] - z8[f"B1|{k}"][gm[k]]),
                                                              initial=0.0) for k in V))}
        assert max(checks.values()) <= 1e-9, checks
        np.savez(PREDS, **{f"{n}|{k}": a for n in CANDIDATES for k, a in P[n].items()})
    assert C2A["season709"] == "route"

    days = {k: (V[k].trip_date - pd.Timestamp(cut[k])).dt.days.to_numpy() for k in V}
    warm = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    q = {k: V[k].train_n.isin((709, 710)).to_numpy() for k in V}
    month = {k: V[k].trip_date.dt.month.to_numpy() for k in V}
    sub = {f"{f}_warm": (f, warm[f]) for f in WARM} | {
        "F1_early": ("F1", days["F1"] < EARLY_DAYS),
        **{f"{f.name}_core": (f.name, V[f.name].train_n.isin(CORE_TRAINS).to_numpy()) for f in FOLDS},
        "F1_709_Mar": ("F1", q["F1"] & (month["F1"] == 3)),
        "F1_709_AprJun": ("F1", q["F1"] & np.isin(month["F1"], (4, 5, 6))),
        "F2_709": ("F2", q["F2"]), "F3_709": ("F3", q["F3"]), "F4_709": ("F4", q["F4"]),
        "F4_all": ("F4", np.ones(len(V["F4"]), bool)), "CSR_all": ("CSR", np.ones(len(V["CSR"]), bool))}
    pools = {"CSQZ_pool": [f.name for f in CS_FOLDS if "QZ" in f.name],
             "CSQB_pool": [f.name for f in CS_FOLDS if "QB" in f.name]}

    def ci(a_name, key, b_name="H17b"):
        if key in pools:
            ks = pools[key]
            val = pd.concat([V[k].assign(trip_id=k + "_" + V[k].trip_id.astype(str)) for k in ks])
            a, b = (np.concatenate([P[x][k] for k in ks]) for x in (a_name, b_name))
        else:
            k, m = sub[key]
            val, a, b = V[k][m], P[a_name][k][m], P[b_name][k][m]
        return boot(val, a, b, ALPHA, NB)

    R = {}
    for n in P:
        preds = {f.name: P[n][f.name] for f in p2.ALL_FOLDS}
        r = p2.summarize(df, preds) | e1.extra_scores(df, preds)
        for key, (k, m) in sub.items():
            v = V[k]
            r.setdefault(key, weighted_rmse(v.occupancy.to_numpy()[m], P[n][k][m], v.n_segments.to_numpy()[m]))
        k = "F2"
        m = warm[k] & (days[k] >= EARLY_DAYS)
        r["F2_warm_late"] = weighted_rmse(V[k].occupancy.to_numpy()[m], P[n][k][m], V[k].n_segments.to_numpy()[m])
        R[n] = r
    keys = [*sub, *pools]
    BM = {f"{n} vs H17b": {k: ci(n, k) for k in keys} for n in CANDIDATES}
    BM["D2 vs D1"] = {k: ci("D2", k, "D1") for k in keys}

    w = 1 / test.n_segments.to_numpy()
    rms = lambda a, b: float(np.sqrt(np.average((P[a]["test"] - P[b]["test"]) ** 2, weights=w)))
    corr = lambda a, b: float(np.corrcoef(P[a]["test"], P[b]["test"])[0, 1])
    tx = {n: {"rms_diff_vs_H17b": rms(n, "H17b"), "pearson_vs_H17b": corr(n, "H17b"),
              "rms_diff_vs_B3_h56": rms(n, "B3_h56"), "pearson_vs_B3_h56": corr(n, "B3_h56")} for n in CANDIDATES}

    above, below = (lambda s: s.endswith("✗")), (lambda s: s.endswith("✓"))
    cores = [f"{f}_core" for f in (*WARM, "F4")]
    verdict = {}
    for n in CANDIDATES:
        r, b = R[n], BM[f"{n} vs H17b"]
        nb = sum(below(b[f"{k}_warm"]) for k in WARM)
        warm_ok = not any(above(b[f"{k}_warm"]) for k in WARM)
        core_ok = not any(above(b[k]) for k in cores)
        t1 = (r["mean3_warm"] <= 0.1013 and nb >= 2 and warm_ok and core_ok
              and not any(above(b[k]) for k in ("F4_all", "CSQZ_pool", "CSR_all")))
        primary = below(b["F1_early"]) or r["mean3_warm"] <= 0.1023
        t2 = primary and warm_ok and core_ok and tx[n]["rms_diff_vs_H17b"] >= 0.005
        verdict[n] = {"mean3_warm": round(r["mean3_warm"], 5), "warm CIs below 0": nb, "no warm CI above 0": warm_ok,
                      "no core CI above 0": core_ok, "F1_early below 0": below(b["F1_early"]),
                      "mean3_warm<=.1023": r["mean3_warm"] <= 0.1023,
                      "verdict": "PROMOTE" if t1 else ("SLOT2" if t2 else "REJECT")}
    gain = R["D2"]["mean3_warm"] - R["D1"]["mean3_warm"]
    pair_bad = [k for k in [*(f"{f}_warm" for f in WARM), *cores] if above(BM["D2 vs D1"][k])]
    ok = [n for n in CANDIDATES if verdict[n]["verdict"] != "REJECT"]
    d2_wins = "D2" in ok and gain <= -0.0005 and not pair_bad
    chosen = "D2" if d2_wins else ("D1" if "D1" in ok else None)

    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F2_warm_late", *cores,
            "F1_709_Mar", "F1_709_AprJun", "F2_709", "F3_709", "F4_709", "F4_all", "F4_GQ", "CSR_all",
            "CSQZ_pool", "CSQB_pool"]
    table = pd.DataFrame(R).loc[cols, ["B3_h56", "H17b", *CANDIDATES]].astype(float).round(4)
    grp = np.select([test.train_n.isin((27, 28)), q["test"]], ["27/28", "709/710"], "731-734")
    win = np.where(test.trip_date < PUB_END, "public", "private")
    expo = pd.DataFrame({"group": grp, "window": win, "month": test.trip_date.dt.month.to_numpy()}
                        | {n: P[n]["test"] for n in P}).groupby(["group", "window", "month"]).mean().round(4)
    total, peak = time.perf_counter() - t0, rss_mb()
    if dry:
        print(f"dry run ok: {len(table)} rows, verdicts {[v['verdict'] for v in verdict.values()]}, RSS {peak:.0f} MB")
        return

    sections = [
        ("Scores (official WRMSE)", table),
        ("Paired trip bootstrap 99% CI, WRMSE(a) - WRMSE(b); check = below 0, cross = above", pd.DataFrame(BM)),
        ("Verdict checks", pd.DataFrame(verdict)),
        ("Test mean prediction by group, window and month (no labels)", expo),
        ("Test exposure", pd.DataFrame(tx).round(5)),
    ]
    head = (f"`scripts/run_v5_t010.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s, peak RSS {peak:.0f} MB. Cross-process checks "
            f"(max |difference|): {checks}. mean3_warm D2 - D1 = {gain:+.5f}; paired D2 - D1 fold CIs above 0: "
            f"{pair_bad}. **Chosen by the fixed rule: {chosen}.**")
    with open(ROOT / "reports" / "v5_t010.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 81, len(old)
    rows = [{"exp_id": f"E{82 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T010", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"combine-{n}",
             "config": json.dumps(C2A | {"core": "T008 B1" if n == "D2" else "H17b", "calendar": "v2"}),
             "protocol_version": "v3", "seed": "0,1,2" if n == "D2" else 0, "runtime_s": round(total, 1),
             "peak_rss_mb": round(peak), "notes": "reports/v5_t010.md",
             "decision": verdict[n]["verdict"] + (" chosen" if n == chosen else "") + " (builder rule output; pending CDO eval)"}
            | {k: round(float(v), 5) for k, v in R[n].items() if k in old.columns} for i, n in enumerate(CANDIDATES)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
