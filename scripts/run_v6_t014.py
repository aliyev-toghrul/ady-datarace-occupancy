"""TASK-014 runner (reports/v6_t014.md §1). Prints and writes aggregates only.

Usage: uv run python scripts/run_v6_t014.py [--dry]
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

from ady import direct_horizon as H  # noqa: E402
from ady.baselines import b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION  # noqa: E402
from ady.combine_v5 import C2A, d1  # noqa: E402
from ady.data import load  # noqa: E402
from ady.features_v2 import H17B  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import CORE_TRAINS, CS_FOLDS, EARLY_DAYS, FOLDS, split  # noqa: E402

assert CALENDAR_VERSION == "v2"
ALPHA, NB = 0.05, 2000
TEST_CUT, PUB_END = "2026-03-01", "2026-04-16"
WARM = ("F1", "F3", "F2")
NEW = H.CONFIGS
BUCKETS = {"d0-6": (0, 6), "d7-13": (7, 13), "d14-27": (14, 27), "d28+": (28, 10**6)}
PREDS = ROOT / "logs" / "v6_t014_preds.npz"


def main():
    dry = "--dry" in sys.argv  # all code paths with 20 rounds; prints no score, writes nothing
    df, test = load("train"), load("test").reset_index(drop=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "src", "scripts", "tests"))
    t0 = time.perf_counter()
    sc = [(f.name, *split(df, f), f.cutoff, f.truncate_route and f.name or "full") for f in p2.ALL_FOLDS]
    sc.append(("test", df, test, TEST_CUT, "full"))
    V = {k: r for k, _, r, _, _ in sc}
    Hh = {k: h for k, h, _, _, _ in sc}
    cut = {k: c for k, _, _, c, _ in sc}
    base = lambda cfg: {k: np.clip(b3_level_profile(Hh[k], V[k], cut[k], cfg), 0, None) for k in V}
    P = {"B3_h56": base({"half_life": 56}), "H17b": base(H17B), "D1": base(C2A)}
    assert all(np.array_equal(P["D1"][k], np.clip(d1(Hh[k], V[k], cut[k]), 0, None)) for k in V)
    P |= {n: {} for n in NEW}
    info, cache = {n: {} for n in H.SPECS}, {}
    for key, hist, rows, c, ck in sc:
        if ck != "full":
            cache = {k: v for k, v in cache.items() if k[0] == "full"}
        for n in H.SPECS:
            ts = time.perf_counter()
            m = H.fit(n, hist, c, cache, ck, rounds=20 if dry else H.ROUNDS)
            P[n][key] = H.predict(m, hist, rows, c)
            info[n][key] = " ".join(f"d{lo}-{hi}:{'D1' if mm is None else it}" for lo, hi, _, mm, it in m)
            print(f"{n} {key} {time.perf_counter() - ts:.0f}s rss {rss_mb():.0f} MB", file=sys.stderr, flush=True)
            del m
            gc.collect()
            assert rss_mb() < 1000, rss_mb()
        P["M3a_ar_pull"][key] = H.m3a(hist, rows, c)
        P["M3b_decayed_dow"][key] = H.m3b(hist, rows, c)
        for n in NEW:
            p = P[n][key]
            assert len(p) == len(rows) and np.isfinite(p).all() and (p >= 0).all(), (n, key)
    if not dry:
        np.savez(PREDS, **{f"{n}|{k}": a for n in NEW for k, a in P[n].items()})

    days = {k: (V[k].trip_date - pd.Timestamp(cut[k])).dt.days.to_numpy() for k in V}
    warm = {f.name: V[f.name].train_n.isin(set(Hh[f.name].train_n)).to_numpy() for f in FOLDS}
    q = {k: V[k].train_n.isin((709, 710)).to_numpy() for k in V}
    sub = {f"{f}_warm": (f, warm[f]) for f in WARM} | {
        "F1_early": ("F1", days["F1"] < EARLY_DAYS), "F1_late": ("F1", days["F1"] >= EARLY_DAYS),
        "F3_late": ("F3", days["F3"] >= EARLY_DAYS),
        **{f"{f.name}_core": (f.name, V[f.name].train_n.isin(CORE_TRAINS).to_numpy()) for f in FOLDS},
        **{f"{f}_709": (f, q[f]) for f in ("F1", "F3", "F2", "F4")},
        "F4_all": ("F4", np.ones(len(V["F4"]), bool)), "F4_27_28": ("F4", V["F4"].train_n.isin((27, 28)).to_numpy()),
        "CSR_all": ("CSR", np.ones(len(V["CSR"]), bool))}
    pools = {"CSQZ_pool": [f.name for f in CS_FOLDS if "QZ" in f.name],
             "CSQB_pool": [f.name for f in CS_FOLDS if "QB" in f.name]}
    # horizon buckets: warm rows on F1/F3/F2, all rows on F4; pool3 = the three warm folds together
    bk = {}
    for f in (*WARM, "F4"):
        for b, (lo, hi) in BUCKETS.items():
            m = (days[f] >= lo) & (days[f] <= hi) & (warm[f] if f in WARM else True)
            if m.any():
                bk[f"{f} {b}"] = [(f, m)]
    for b in BUCKETS:
        bk[f"pool3 {b}"] = [x for f in WARM if f"{f} {b}" in bk for x in bk[f"{f} {b}"]]

    def arrays(parts, a, b, by_date):
        vals, pa, pb = [], [], []
        for k, m in parts:
            v = V[k][m]
            unit = v.trip_date.astype(str) if by_date else v.trip_id.astype(str)
            vals.append(v.assign(trip_id=k + "_" + unit))
            pa.append(P[a][k][m])
            pb.append(P[b][k][m])
        return pd.concat(vals), np.concatenate(pa), np.concatenate(pb)

    def parts_of(key):
        if key in pools:
            return [(k, np.ones(len(V[k]), bool)) for k in pools[key]]
        return bk[key] if key in bk else [sub[key]]

    def ci(a, key, b, by_date=False):
        val, pa, pb = arrays(parts_of(key), a, b, by_date)
        return boot(val, pa, pb, ALPHA, NB)

    def score(n, key):
        val, pa, _ = arrays(parts_of(key), n, n, False)
        return weighted_rmse(val.occupancy.to_numpy(), pa, val.n_segments.to_numpy())

    S = {}
    for n in P:
        preds = {f.name: P[n][f.name] for f in p2.ALL_FOLDS}
        S[n] = p2.summarize(df, preds) | e1.extra_scores(df, preds) | {k: score(n, k) for k in sub}
    keys = [*sub, *pools]
    dkeys = ["F1_warm", "F3_warm", "F2_warm", "F1_early", "F1 d0-6", "F3 d0-6", "F2 d0-6", "pool3 d0-6"]
    tkeys = [*keys, "F1 d0-6", "F3 d0-6", "F2 d0-6", "pool3 d0-6"]
    BM = {f"{n} vs {b}": {k: ci(n, k, b) for k in tkeys} for n in NEW for b in ("D1", "B3_h56")}
    BD = {f"{n} vs {b}": {k: ci(n, k, b, True) for k in dkeys} for n in NEW for b in ("D1", "B3_h56")}
    HB = pd.DataFrame({n: {k: score(n, k) for k in bk} for n in P}).round(4)
    BH = pd.DataFrame({f"{n} vs D1": {k: ci(n, k, "D1") for k in bk} for n in NEW})

    w = 1 / test.n_segments.to_numpy()
    pub = (test.trip_date < PUB_END).to_numpy()
    tx = {}
    for n in NEW:
        d = P[n]["test"] - P["D1"]["test"]
        ch = np.abs(d) > 1e-12
        tx[n] = {"pearson_vs_D1": float(np.corrcoef(P[n]["test"], P["D1"]["test"])[0, 1]),
                 "rms_diff_vs_D1": float(np.sqrt(np.average(d**2, weights=w))),
                 "weight_share_changed_public": float(w[ch & pub].sum() / w[pub].sum()),
                 "weight_share_changed_private": float(w[ch & ~pub].sum() / w[~pub].sum()),
                 "mean_pred": float(np.average(P[n]["test"], weights=w)),
                 "mean_pred_D1": float(np.average(P["D1"]["test"], weights=w))}
    grp = np.select([test.train_n.isin((27, 28)), q["test"]], ["27/28", "709/710"], "731-734")
    expo = pd.DataFrame({"group": grp, "month": test.trip_date.dt.month.to_numpy()} | {n: P[n]["test"] for n in P}) \
        .groupby(["group", "month"]).mean().round(4)
    cols = ["mean3_warm", "F1_warm", "F3_warm", "F2_warm", "F1_early", "F1_late", "F3_late", "F1_core", "F3_core",
            "F2_core", "F4_core", "F1_709", "F3_709", "F2_709", "F4_709", "F4_all", "F4_27_28", "CSR_all",
            "CSQZ_pool", "CSQB_pool"]
    for n in P:
        S[n] |= {k: score(n, k) for k in pools}
    table = pd.DataFrame(S).loc[cols, ["B3_h56", "H17b", "D1", *NEW]].astype(float).round(4)

    above, below = (lambda s: s.endswith("✗")), (lambda s: s.endswith("✓"))
    guard = ["F1_warm", "F3_warm", "F2_warm", "F1_early", *(f"{f}_core" for f in (*WARM, "F4")), "F4_all",
             "CSR_all", "CSQZ_pool"]
    verdict = {}
    for n in NEW:
        b, bd = BM[f"{n} vs D1"], BD[f"{n} vs D1"]
        gain = {"mean3_warm<=D1-.001": S[n]["mean3_warm"] <= S["D1"]["mean3_warm"] - 0.001,
                "F1_early below 0 (trip and date)": below(b["F1_early"]) and below(bd["F1_early"]),
                "pool3 d0-6 below 0 (date)": below(bd["pool3 d0-6"])}
        bad = [k for k in guard if above(b[k])] + [f"{k} (date)" for k in dkeys if above(bd[k])]
        verdict[n] = gain | {"guard CIs above 0": ", ".join(bad) or "none",
                             "verdict": "CANDIDATE" if any(gain.values()) and not bad else "REJECT"}

    total, peak = time.perf_counter() - t0, rss_mb()
    if dry:
        print(f"dry ok in {total:.0f}s, rss {peak:.0f} MB, table {table.shape}, HB {HB.shape}", info)
        return
    sections = [
        ("Scores (official WRMSE)", table),
        ("Horizon buckets (WRMSE; warm rows on F1/F3/F2, all rows on F4)", HB),
        ("Horizon buckets: paired trip bootstrap 95% CI vs D1; check = below 0, cross = above", BH),
        ("Paired trip bootstrap 95% CI, WRMSE(a) - WRMSE(b)", pd.DataFrame(BM)),
        ("Paired date-clustered bootstrap 95% CI, WRMSE(a) - WRMSE(b)", pd.DataFrame(BD)),
        ("Verdict checks (builder rule from §1)", pd.DataFrame(verdict)),
        ("best_iter per horizon bucket (3 seeds); D1 = too few rows, no model", pd.DataFrame(info)),
        ("Test exposure vs D1 (no labels)", pd.DataFrame(tx).round(5)),
        ("Test mean prediction by group and month (no labels)", expo)]
    head = (f"`scripts/run_v6_t014.py` at git `{sha}`{' (+uncommitted changes)' if dirty else ''}, "
            f"{dt.datetime.now():%Y-%m-%d %H:%M}. Wall {total:.0f} s, peak RSS {peak:.0f} MB.")
    with open(ROOT / "reports" / "v6_t014.md", "a") as fh:
        fh.write("\n## 2. Results (calendar v2)\n\n" + head + "\n\n"
                 + "".join(f"### {t}\n\n{d.to_markdown()}\n\n" for t, d in sections))
    ledger = ROOT / "experiments" / "ledger.csv"
    old = pd.read_csv(ledger)
    assert len(old) == 83, len(old)
    rows = [{"exp_id": f"E{88 + i:03d}_{n}_calv2", "date": dt.date.today().isoformat(), "agent": "claude-code",
             "hypothesis_id": "T014", "git_sha": sha + ("+dirty" if dirty else ""), "model": f"direct-{n}",
             "config": json.dumps({"half_life": H.HALF_LIFE, "pull": [H.ALPHA0, H.TAU, H.PULL_HL, H.PULL_M],
                                   "fd_half_life": H.FD_HL, "calendar": "v2"}),
             "protocol_version": "v3", "seed": "0,1,2" if n in H.SPECS else 0, "runtime_s": round(total, 1),
             "peak_rss_mb": round(peak), "notes": "reports/v6_t014.md",
             "decision": verdict[n]["verdict"] + " (builder rule output; pending AGY review)"}
            | {k: round(float(v), 5) for k, v in S[n].items() if k in old.columns} for i, n in enumerate(NEW)]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(ledger, index=False)
    print(head)
    for title, d in sections:
        print(f"\n## {title}\n{d.to_string()}")


if __name__ == "__main__":
    main()
